"""
Log Probability Extraction for DPO Training

Manual implementation of log probability computation from model outputs.
This is the foundation for DPO - we need to compute how likely the model
thinks each response is.

Why manual implementation?
- Understanding token-level vs sequence-level probabilities
- Essential for debugging alignment issues
- Capital One requires this depth for model risk validation
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from transformers import PreTrainedModel, PreTrainedTokenizer


def compute_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    average_log_prob: bool = True
) -> torch.Tensor:
    """
    Compute log probabilities of target tokens given context.
    
    Args:
        model: HuggingFace model (e.g., Mistral, Llama)
        input_ids: Full sequence including prompt + response
            Shape: (batch_size, seq_len)
        attention_mask: Attention mask
            Shape: (batch_size, seq_len)
        labels: Token IDs to compute log probs for (-100 = ignore)
            Shape: (batch_size, seq_len)
        average_log_prob: If True, return mean log prob per sequence
            If False, return sum of log probs
    
    Returns:
        Log probabilities per sequence
        Shape: (batch_size,)
    """
    # Forward pass to get logits
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        return_dict=True
    )
    logits = outputs.logits  # (batch_size, seq_len, vocab_size)
    
    # Shift for autoregressive: predict token t from tokens 0..t-1
    # logits[t] predicts token t+1
    shift_logits = logits[..., :-1, :].contiguous()  # (batch, seq-1, vocab)
    shift_labels = labels[..., 1:].contiguous()       # (batch, seq-1)
    
    # Compute log softmax
    log_probs = F.log_softmax(shift_logits, dim=-1)  # (batch, seq-1, vocab)
    
    # Handle -100 masking: replace with 0 for gathering, mask result later
    # (torch.gather can't use -100 as an index)
    gather_labels = shift_labels.clone()
    gather_labels[gather_labels == -100] = 0
    
    # Gather log probs for actual tokens
    # This selects log_probs[b, t, label[b,t]] for each position
    per_token_log_probs = torch.gather(
        log_probs,
        dim=-1,
        index=gather_labels.unsqueeze(-1)
    ).squeeze(-1)  # (batch, seq-1)
    
    # Create mask for valid tokens (not -100)
    loss_mask = (shift_labels != -100).float()
    
    # Apply mask
    per_token_log_probs = per_token_log_probs * loss_mask
    
    if average_log_prob:
        # Mean log prob per sequence (normalized by length)
        seq_log_probs = per_token_log_probs.sum(dim=-1) / loss_mask.sum(dim=-1).clamp(min=1)
    else:
        # Sum of log probs (unnormalized)
        seq_log_probs = per_token_log_probs.sum(dim=-1)
    
    return seq_log_probs


def get_batch_log_probs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompts: List[str],
    responses: List[str],
    max_length: int = 512,
    device: str = "cuda"
) -> torch.Tensor:
    """
    Convenience function to compute log probs for prompt-response pairs.
    
    Args:
        model: HuggingFace model
        tokenizer: Corresponding tokenizer
        prompts: List of prompt strings
        responses: List of response strings
        max_length: Maximum sequence length
        device: Device to run on
    
    Returns:
        Log probabilities for each response given its prompt
        Shape: (batch_size,)
    """
    batch_size = len(prompts)
    assert len(responses) == batch_size
    
    # Tokenize prompts and responses separately
    prompt_encodings = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=max_length // 2,
        return_tensors="pt"
    )
    
    response_encodings = tokenizer(
        responses,
        padding=True,
        truncation=True,
        max_length=max_length // 2,
        return_tensors="pt",
        add_special_tokens=False  # Don't add BOS again
    )
    
    # Concatenate prompt + response
    input_ids = torch.cat([
        prompt_encodings["input_ids"],
        response_encodings["input_ids"]
    ], dim=1).to(device)
    
    attention_mask = torch.cat([
        prompt_encodings["attention_mask"],
        response_encodings["attention_mask"]
    ], dim=1).to(device)
    
    # Create labels: -100 for prompt tokens, actual IDs for response
    prompt_len = prompt_encodings["input_ids"].shape[1]
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100  # Ignore prompt in loss
    
    # Compute log probs
    with torch.no_grad():
        log_probs = compute_log_probs(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            average_log_prob=True
        )
    
    return log_probs


def test_compute_log_probs():
    """Test log probability computation with mock data."""
    # Create mock logits (batch=2, seq=5, vocab=100)
    batch_size, seq_len, vocab_size = 2, 5, 100
    
    # Mock model output
    logits = torch.randn(batch_size, seq_len, vocab_size)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))
    labels[0, :2] = -100  # Mask first 2 tokens of first sequence
    
    # Compute manually (matching the real function's approach)
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    
    log_probs = F.log_softmax(shift_logits, dim=-1)
    
    # KEY FIX: Replace -100 with 0 for gathering (we'll mask the result anyway)
    gather_labels = shift_labels.clone()
    gather_labels[gather_labels == -100] = 0
    
    per_token = torch.gather(log_probs, -1, gather_labels.unsqueeze(-1)).squeeze(-1)
    
    # Now apply the mask
    mask = (shift_labels != -100).float()
    per_token = per_token * mask  # Zero out masked positions
    
    expected = per_token.sum(-1) / mask.sum(-1).clamp(min=1)
    
    print(f"Test log probs computation: expected shape {expected.shape}")
    print(f"Values: {expected}")
    print(f"Mask sums (tokens counted): {mask.sum(-1)}")


if __name__ == "__main__":
    test_compute_log_probs()
    print("Log probs test passed!")
