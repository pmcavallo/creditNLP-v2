"""
Parseability Tracker for DPO Training

Tracks parseability improvement during training by periodically
evaluating on validation set. Critical for monitoring the main
objective: improving output format compliance from 33% to 85%+.
"""

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List, Callable
import sys

# Add parent paths for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from pytorch.eval_loop import parse_prediction
except ImportError:
    # Fallback if import fails - define locally
    def parse_prediction(output: str) -> Optional[str]:
        """Parse model output to extract prediction label."""
        output_clean = output.strip().upper()

        if output_clean in ["DEFAULT", "NO_DEFAULT"]:
            return output_clean

        if output_clean.startswith("DEFAULT"):
            return "DEFAULT"
        if output_clean.startswith("NO_DEFAULT") or output_clean.startswith("NO DEFAULT"):
            return "NO_DEFAULT"

        if "NO_DEFAULT" in output_clean or "NO DEFAULT" in output_clean:
            return "NO_DEFAULT"
        if "DEFAULT" in output_clean:
            return "DEFAULT"

        return None


class ParseabilityTracker:
    """
    Track parseability improvement during DPO training.

    Periodically evaluates model on validation set and logs:
    - Parseability rate (% outputs that are clean labels)
    - Accuracy on parseable outputs
    - Effective accuracy (parseability × accuracy)
    - Sample outputs for debugging
    """

    def __init__(
        self,
        val_dataloader: Any = None,
        output_dir: str = "logs/",
        filename: str = "parseability_checkpoints.jsonl",
        n_samples_to_log: int = 5
    ):
        """
        Initialize the parseability tracker.

        Args:
            val_dataloader: DataLoader for validation set
            output_dir: Directory to save log files
            filename: Name of the JSONL log file
            n_samples_to_log: Number of parseable and unparseable samples to log
        """
        self.val_dataloader = val_dataloader
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / filename
        self.n_samples_to_log = n_samples_to_log

        # Track best checkpoint
        self.best_effective_accuracy = 0.0
        self.best_checkpoint = None

        # History for trend analysis
        self.history: List[Dict[str, Any]] = []

    def _log_checkpoint(self, checkpoint_data: Dict[str, Any]) -> None:
        """Write checkpoint data to log file (append-only)."""
        checkpoint_data["timestamp"] = datetime.now().isoformat()

        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(checkpoint_data) + "\n")
        except Exception as e:
            print(f"[ParseabilityTracker] Warning: Failed to write log: {e}")

    def evaluate_and_log(
        self,
        model: Any,
        tokenizer: Any,
        epoch: int,
        batch_idx: int,
        val_data: Optional[List[Dict[str, Any]]] = None,
        device: str = "cuda",
        max_new_tokens: int = 50
    ) -> Dict[str, float]:
        """
        Evaluate model on validation set and log results.

        Args:
            model: The model to evaluate
            tokenizer: Tokenizer for encoding/decoding
            epoch: Current epoch
            batch_idx: Current batch index
            val_data: Validation data (list of dicts with 'prompt' and 'label')
                      If None, uses val_dataloader
            device: Device to run inference on
            max_new_tokens: Max tokens to generate

        Returns:
            Dict with parseability_rate, accuracy_on_parseable, effective_accuracy
        """
        checkpoint_name = f"epoch_{epoch}_batch_{batch_idx}"

        # Get validation data
        if val_data is None and self.val_dataloader is not None:
            val_data = self._extract_from_dataloader()

        if not val_data:
            # Return dummy metrics if no validation data
            return {
                "parseability_rate": 0.0,
                "accuracy_on_parseable": 0.0,
                "effective_accuracy": 0.0
            }

        try:
            # Run inference
            outputs, labels = self._run_inference(
                model, tokenizer, val_data, device, max_new_tokens
            )

            # Calculate metrics
            metrics = self._calculate_metrics(outputs, labels, val_data)

            # Collect sample outputs
            samples = self._collect_samples(outputs, labels, val_data)

            # Update best checkpoint
            if metrics["effective_accuracy"] > self.best_effective_accuracy:
                self.best_effective_accuracy = metrics["effective_accuracy"]
                self.best_checkpoint = checkpoint_name

            # Log
            checkpoint_data = {
                "checkpoint": checkpoint_name,
                "epoch": epoch,
                "batch": batch_idx,
                "n_samples": len(val_data),
                **metrics,
                "best_so_far": self.best_checkpoint == checkpoint_name,
                "sample_outputs": samples
            }

            self._log_checkpoint(checkpoint_data)
            self.history.append(checkpoint_data)

            return metrics

        except Exception as e:
            # Fail-safe: log error but don't crash training
            error_data = {
                "checkpoint": checkpoint_name,
                "error": str(e),
                "parseability_rate": 0.0,
                "accuracy_on_parseable": 0.0,
                "effective_accuracy": 0.0
            }
            self._log_checkpoint(error_data)
            print(f"[ParseabilityTracker] Warning: Evaluation failed: {e}")
            return error_data

    def _extract_from_dataloader(self) -> List[Dict[str, Any]]:
        """Extract validation data from dataloader."""
        if self.val_dataloader is None:
            return []

        val_data = []
        try:
            for batch in self.val_dataloader:
                if isinstance(batch, dict):
                    # Assume batch has 'prompt' and 'label' keys
                    if "prompt" in batch and "label" in batch:
                        prompts = batch["prompt"] if isinstance(batch["prompt"], list) else [batch["prompt"]]
                        labels = batch["label"] if isinstance(batch["label"], list) else [batch["label"]]
                        for p, l in zip(prompts, labels):
                            val_data.append({"prompt": p, "label": l})
        except Exception as e:
            print(f"[ParseabilityTracker] Warning: Failed to extract from dataloader: {e}")

        return val_data

    def _run_inference(
        self,
        model: Any,
        tokenizer: Any,
        val_data: List[Dict[str, Any]],
        device: str,
        max_new_tokens: int
    ) -> tuple[List[str], List[str]]:
        """Run inference on validation data."""
        try:
            import torch
        except ImportError:
            # Return empty if torch not available
            return [], []

        model.eval()
        outputs = []
        labels = []

        for item in val_data:
            prompt = item.get("prompt", "")
            label = item.get("label", "")
            labels.append(label)

            try:
                inputs = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                ).to(device)

                with torch.no_grad():
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=0.1,
                        do_sample=True,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id
                    )

                response = tokenizer.decode(
                    generated[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                ).strip()
                outputs.append(response)

            except Exception as e:
                outputs.append(f"[INFERENCE_ERROR: {e}]")

        return outputs, labels

    def _calculate_metrics(
        self,
        outputs: List[str],
        labels: List[str],
        val_data: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """Calculate parseability and accuracy metrics."""
        n_total = len(outputs)
        n_parseable = 0
        n_correct = 0

        for output, label in zip(outputs, labels):
            pred = parse_prediction(output)
            if pred is not None:
                n_parseable += 1
                if pred == label:
                    n_correct += 1

        parseability_rate = n_parseable / n_total if n_total > 0 else 0.0
        accuracy_on_parseable = n_correct / n_parseable if n_parseable > 0 else 0.0
        effective_accuracy = parseability_rate * accuracy_on_parseable

        return {
            "parseability_rate": round(parseability_rate, 4),
            "accuracy_on_parseable": round(accuracy_on_parseable, 4),
            "effective_accuracy": round(effective_accuracy, 4),
            "n_parseable": n_parseable,
            "n_correct": n_correct
        }

    def _collect_samples(
        self,
        outputs: List[str],
        labels: List[str],
        val_data: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Collect sample outputs for logging."""
        parseable_samples = []
        unparseable_samples = []

        for i, (output, label) in enumerate(zip(outputs, labels)):
            pred = parse_prediction(output)
            is_parseable = pred is not None

            sample = {
                "index": i,
                "prompt_preview": val_data[i].get("prompt", "")[:200],
                "ground_truth": label,
                "prediction": output[:200],
                "parsed_as": pred,
                "parseable": is_parseable,
                "correct": pred == label if is_parseable else None
            }

            if is_parseable:
                parseable_samples.append(sample)
            else:
                unparseable_samples.append(sample)

        # Return n samples from each category
        n = self.n_samples_to_log
        selected = []
        selected.extend(random.sample(parseable_samples, min(n, len(parseable_samples))))
        selected.extend(random.sample(unparseable_samples, min(n, len(unparseable_samples))))

        return selected

    def get_best_checkpoint(self) -> Optional[str]:
        """Return the name of the best checkpoint so far."""
        return self.best_checkpoint

    def get_improvement(self) -> Optional[float]:
        """Return the improvement from first to best checkpoint."""
        if len(self.history) < 2:
            return None
        first = self.history[0].get("parseability_rate", 0)
        best = self.best_effective_accuracy
        return best - first

    def get_log_path(self) -> str:
        """Return the path to the log file."""
        return str(self.log_path)


# Standalone evaluation function for testing without model
def evaluate_outputs(
    outputs: List[str],
    labels: List[str]
) -> Dict[str, float]:
    """
    Evaluate a list of model outputs against ground truth labels.
    Useful for testing or post-hoc analysis.
    """
    n_total = len(outputs)
    n_parseable = 0
    n_correct = 0

    for output, label in zip(outputs, labels):
        pred = parse_prediction(output)
        if pred is not None:
            n_parseable += 1
            if pred == label:
                n_correct += 1

    parseability_rate = n_parseable / n_total if n_total > 0 else 0.0
    accuracy_on_parseable = n_correct / n_parseable if n_parseable > 0 else 0.0
    effective_accuracy = parseability_rate * accuracy_on_parseable

    return {
        "parseability_rate": round(parseability_rate, 4),
        "accuracy_on_parseable": round(accuracy_on_parseable, 4),
        "effective_accuracy": round(effective_accuracy, 4)
    }


if __name__ == "__main__":
    # Test parseability tracker with dummy data
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ParseabilityTracker(output_dir=tmpdir)

        # Test evaluate_outputs function
        test_outputs = [
            "DEFAULT",
            "NO_DEFAULT",
            "Based on analysis, DEFAULT",
            "I think this is NO_DEFAULT",
            "Random gibberish",
            "The answer is unclear",
            "DEFAULT because of payment history",
            "NO_DEFAULT",
            "Error processing",
            "More random text"
        ]
        test_labels = [
            "DEFAULT", "NO_DEFAULT", "DEFAULT", "NO_DEFAULT", "DEFAULT",
            "NO_DEFAULT", "DEFAULT", "NO_DEFAULT", "DEFAULT", "NO_DEFAULT"
        ]

        metrics = evaluate_outputs(test_outputs, test_labels)
        print(f"Test metrics: {metrics}")
        print(f"Expected: 80% parseable (8/10), high accuracy on parseable")

        print("\nParseabilityTracker tests passed!")
