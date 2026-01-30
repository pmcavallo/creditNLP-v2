"""
Custom Data Collator for DPO Training

Handles batching of preference pairs (chosen/rejected responses).
Manual implementation to understand the data flow in DPO training.

Why manual implementation?
- DPO requires specific data structure (prompt, chosen, rejected)
- Understanding padding and masking for preference pairs
- Capital One requires this depth for model validation
"""

import torch
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from transformers import PreTrainedTokenizer


@dataclass
class DPOBatch:
    """Container for a batch of DPO training data."""
    prompt_input_ids: torch.Tensor
    prompt_attention_mask: torch.Tensor
    chosen_input_ids: torch.Tensor
    chosen_attention_mask: torch.Tensor
    chosen_labels: torch.Tensor
    rejected_input_ids: torch.Tensor
    rejected_attention_mask: torch.Tensor
    rejected_labels: torch.Tensor


class DPODataCollator:
    """
    Collator for DPO training data.
    
    Takes a list of preference examples and creates batched tensors
    suitable for DPO training.
    
    Each example should have:
    - prompt: The input prompt
    - chosen: The preferred response
    - rejected: The dispreferred response
    """
    
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        max_prompt_length: int = 256,
        padding: str = "max_length",
        truncation: bool = True
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.padding = padding
        self.truncation = truncation
        
        # Ensure tokenizer has pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def __call__(self, examples: List[Dict[str, str]]) -> DPOBatch:
        """
        Collate a list of preference examples into a batch.
        
        Args:
            examples: List of dicts with keys: prompt, chosen, rejected
        
        Returns:
            DPOBatch with tokenized and padded tensors
        """
        prompts = [ex["prompt"] for ex in examples]
        chosen_responses = [ex["chosen"] for ex in examples]
        rejected_responses = [ex["rejected"] for ex in examples]
        
        # Tokenize prompts
        prompt_encodings = self.tokenizer(
            prompts,
            padding=self.padding,
            truncation=self.truncation,
            max_length=self.max_prompt_length,
            return_tensors="pt"
        )
        
        # Tokenize chosen responses (concatenated with prompts)
        chosen_texts = [p + c for p, c in zip(prompts, chosen_responses)]
        chosen_encodings = self.tokenizer(
            chosen_texts,
            padding=self.padding,
            truncation=self.truncation,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Tokenize rejected responses (concatenated with prompts)
        rejected_texts = [p + r for p, r in zip(prompts, rejected_responses)]
        rejected_encodings = self.tokenizer(
            rejected_texts,
            padding=self.padding,
            truncation=self.truncation,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Create labels: mask prompt tokens with -100
        chosen_labels = self._create_labels(
            chosen_encodings["input_ids"],
            prompt_encodings["input_ids"]
        )
        rejected_labels = self._create_labels(
            rejected_encodings["input_ids"],
            prompt_encodings["input_ids"]
        )
        
        return DPOBatch(
            prompt_input_ids=prompt_encodings["input_ids"],
            prompt_attention_mask=prompt_encodings["attention_mask"],
            chosen_input_ids=chosen_encodings["input_ids"],
            chosen_attention_mask=chosen_encodings["attention_mask"],
            chosen_labels=chosen_labels,
            rejected_input_ids=rejected_encodings["input_ids"],
            rejected_attention_mask=rejected_encodings["attention_mask"],
            rejected_labels=rejected_labels
        )
    
    def _create_labels(
        self,
        input_ids: torch.Tensor,
        prompt_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Create labels tensor with prompt tokens masked.
        
        Args:
            input_ids: Full sequence (prompt + response)
            prompt_ids: Just the prompt
        
        Returns:
            Labels with -100 for prompt positions
        """
        labels = input_ids.clone()
        batch_size = input_ids.shape[0]
        
        for i in range(batch_size):
            # Find where prompt ends (excluding padding)
            prompt_mask = prompt_ids[i] != self.tokenizer.pad_token_id
            prompt_len = prompt_mask.sum().item()
            
            # Mask prompt tokens
            labels[i, :prompt_len] = -100
            
            # Also mask padding tokens
            pad_mask = input_ids[i] == self.tokenizer.pad_token_id
            labels[i, pad_mask] = -100
        
        return labels


def test_collator():
    """Test the DPO data collator."""
    from transformers import AutoTokenizer
    
    # Use a small tokenizer for testing
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    collator = DPODataCollator(tokenizer, max_length=64, max_prompt_length=32)
    
    examples = [
        {
            "prompt": "Predict default risk: ",
            "chosen": "DEFAULT",
            "rejected": "Based on my analysis, the application shows signs of high risk..."
        },
        {
            "prompt": "Evaluate this loan application: ",
            "chosen": "NO_DEFAULT",
            "rejected": "After reviewing the financial indicators and market conditions..."
        }
    ]
    
    batch = collator(examples)
    
    print(f"Prompt shape: {batch.prompt_input_ids.shape}")
    print(f"Chosen shape: {batch.chosen_input_ids.shape}")
    print(f"Rejected shape: {batch.rejected_input_ids.shape}")
    print(f"Chosen labels shape: {batch.chosen_labels.shape}")
    
    # Check that some labels are -100 (masked)
    assert (batch.chosen_labels == -100).any()
    print("Collator test passed!")


if __name__ == "__main__":
    test_collator()
