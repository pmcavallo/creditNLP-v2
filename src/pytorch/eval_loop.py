"""
Custom Evaluation Loop for DPO Training

Manual implementation without using HuggingFace Trainer.
This demonstrates understanding of the full training/eval pipeline.

Why manual implementation?
- Full control over evaluation metrics
- Custom logging and monitoring
- Capital One requires ability to debug at this level
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from tqdm import tqdm
import json
from datetime import datetime
from pathlib import Path

from transformers import PreTrainedModel, PreTrainedTokenizer


@dataclass
class EvalMetrics:
    """Container for evaluation metrics."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    parseability_rate: float
    avg_output_length: float
    predictions: List[Dict[str, Any]] = field(default_factory=list)


def run_inference(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompts: List[str],
    max_new_tokens: int = 50,
    temperature: float = 0.1,
    device: str = "cuda"
) -> List[str]:
    """
    Run inference on a batch of prompts.
    
    Args:
        model: The model to evaluate
        tokenizer: Tokenizer for encoding/decoding
        prompts: List of input prompts
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        device: Device to run on
    
    Returns:
        List of generated responses
    """
    model.eval()
    responses = []
    
    for prompt in tqdm(prompts, desc="Running inference"):
        # Tokenize
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode (only the new tokens)
        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        responses.append(response.strip())
    
    return responses


def parse_prediction(output: str) -> Optional[str]:
    """
    Parse model output to extract prediction label.
    
    Returns:
        "DEFAULT" or "NO_DEFAULT" if parseable, None otherwise
    """
    output_clean = output.strip().upper()
    
    # Direct match
    if output_clean in ["DEFAULT", "NO_DEFAULT"]:
        return output_clean
    
    # Check if it starts with the label
    if output_clean.startswith("DEFAULT"):
        return "DEFAULT"
    if output_clean.startswith("NO_DEFAULT") or output_clean.startswith("NO DEFAULT"):
        return "NO_DEFAULT"
    
    # Check if label appears anywhere
    if "NO_DEFAULT" in output_clean or "NO DEFAULT" in output_clean:
        return "NO_DEFAULT"
    if "DEFAULT" in output_clean:
        return "DEFAULT"
    
    return None


def evaluate_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    test_data: List[Dict[str, Any]],
    max_new_tokens: int = 50,
    device: str = "cuda",
    output_dir: Optional[str] = None
) -> EvalMetrics:
    """
    Evaluate model on test set.
    
    Args:
        model: Model to evaluate
        tokenizer: Tokenizer
        test_data: List of test examples with 'prompt' and 'label' keys
        max_new_tokens: Max tokens to generate
        device: Device to run on
        output_dir: Directory to save detailed results
    
    Returns:
        EvalMetrics with accuracy, precision, recall, F1, parseability
    """
    prompts = [ex["prompt"] for ex in test_data]
    true_labels = [ex["label"] for ex in test_data]
    
    # Run inference
    outputs = run_inference(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        device=device
    )
    
    # Parse predictions
    predictions = []
    parseable_count = 0
    total_output_length = 0
    
    # For classification metrics
    tp = fp = tn = fn = 0
    
    for i, (output, true_label) in enumerate(zip(outputs, true_labels)):
        pred_label = parse_prediction(output)
        is_parseable = pred_label is not None
        
        if is_parseable:
            parseable_count += 1
            
            # Compute confusion matrix entries
            if true_label == "DEFAULT":
                if pred_label == "DEFAULT":
                    tp += 1
                else:
                    fn += 1
            else:  # true_label == "NO_DEFAULT"
                if pred_label == "NO_DEFAULT":
                    tn += 1
                else:
                    fp += 1
        
        total_output_length += len(output)
        
        predictions.append({
            "index": i,
            "prompt": prompts[i][:100] + "...",  # Truncate for storage
            "output": output,
            "predicted_label": pred_label,
            "true_label": true_label,
            "parseable": is_parseable,
            "correct": pred_label == true_label if is_parseable else None
        })
    
    # Compute metrics
    n = len(test_data)
    n_parseable = parseable_count
    
    parseability_rate = n_parseable / n if n > 0 else 0
    avg_output_length = total_output_length / n if n > 0 else 0
    
    # Classification metrics (on parseable only)
    if n_parseable > 0:
        accuracy = (tp + tn) / n_parseable
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    else:
        accuracy = precision = recall = f1_score = 0
    
    metrics = EvalMetrics(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        parseability_rate=parseability_rate,
        avg_output_length=avg_output_length,
        predictions=predictions
    )
    
    # Save results if output_dir specified
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        results = {
            "timestamp": datetime.now().isoformat(),
            "n_samples": n,
            "n_parseable": n_parseable,
            "metrics": {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
                "parseability_rate": parseability_rate,
                "avg_output_length": avg_output_length
            },
            "confusion_matrix": {
                "true_positives": tp,
                "true_negatives": tn,
                "false_positives": fp,
                "false_negatives": fn
            },
            "predictions": predictions
        }
        
        with open(output_path / "eval_results.json", "w") as f:
            json.dump(results, f, indent=2)
    
    return metrics


def print_eval_summary(metrics: EvalMetrics):
    """Print a summary of evaluation metrics."""
    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Parseability Rate: {metrics.parseability_rate:.1%}")
    print(f"Accuracy (on parseable): {metrics.accuracy:.1%}")
    print(f"Precision: {metrics.precision:.1%}")
    print(f"Recall: {metrics.recall:.1%}")
    print(f"F1 Score: {metrics.f1_score:.3f}")
    print(f"Avg Output Length: {metrics.avg_output_length:.1f} chars")
    print("=" * 50)


if __name__ == "__main__":
    # Test with mock data
    test_data = [
        {"prompt": "Test prompt 1", "label": "DEFAULT"},
        {"prompt": "Test prompt 2", "label": "NO_DEFAULT"},
    ]
    
    # Test parse_prediction
    assert parse_prediction("DEFAULT") == "DEFAULT"
    assert parse_prediction("NO_DEFAULT") == "NO_DEFAULT"
    assert parse_prediction("Based on analysis... DEFAULT") == "DEFAULT"
    assert parse_prediction("random text") is None
    
    print("Eval loop tests passed!")
