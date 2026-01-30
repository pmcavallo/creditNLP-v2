"""
Sample Output Logger for DPO Training

Saves model predictions during training for manual inspection.
Critical for debugging parseability issues and understanding
what the model is actually outputting.
"""

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List
import sys

# Add parent paths for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from pytorch.eval_loop import parse_prediction
except ImportError:
    # Fallback if import fails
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


class SampleLogger:
    """
    Save model predictions during training for manual inspection.

    Captures:
    - Application text (truncated)
    - Ground truth label
    - Model prediction
    - Whether it's parseable
    - Whether it's correct (if parseable)

    All saved to JSONL for easy analysis.
    """

    def __init__(
        self,
        output_dir: str = "logs/",
        filename: str = "sample_outputs.jsonl",
        n_samples: int = 5,
        text_truncate_length: int = 200
    ):
        """
        Initialize the sample logger.

        Args:
            output_dir: Directory to save log files
            filename: Name of the JSONL log file
            n_samples: Number of samples to log per checkpoint
            text_truncate_length: Max characters for application text
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / filename
        self.n_samples = n_samples
        self.text_truncate_length = text_truncate_length

        # Track logged samples
        self._sample_count = 0

    def _log_sample(self, sample: Dict[str, Any]) -> None:
        """Write a single sample to the log file (append-only)."""
        sample["timestamp"] = datetime.now().isoformat()
        sample["sample_id"] = self._sample_count
        self._sample_count += 1

        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[SampleLogger] Warning: Failed to write sample: {e}")

    def log_samples(
        self,
        model: Any,
        tokenizer: Any,
        val_data: List[Dict[str, Any]],
        epoch: int,
        batch_idx: int,
        device: str = "cuda",
        max_new_tokens: int = 50
    ) -> int:
        """
        Generate and log sample outputs from the model.

        Args:
            model: The model to evaluate
            tokenizer: Tokenizer for encoding/decoding
            val_data: Validation data (list of dicts with 'prompt' and 'label')
            epoch: Current epoch
            batch_idx: Current batch index
            device: Device to run inference on
            max_new_tokens: Max tokens to generate

        Returns:
            Number of samples logged
        """
        checkpoint = f"epoch_{epoch}_batch_{batch_idx}"

        # Sample random indices
        n_to_sample = min(self.n_samples, len(val_data))
        indices = random.sample(range(len(val_data)), n_to_sample)

        logged = 0
        for idx in indices:
            try:
                item = val_data[idx]
                prompt = item.get("prompt", "")
                label = item.get("label", "")
                app_id = item.get("application_id", f"IDX-{idx:04d}")

                # Run inference
                output = self._run_single_inference(
                    model, tokenizer, prompt, device, max_new_tokens
                )

                # Parse and evaluate
                parsed = parse_prediction(output)
                is_parseable = parsed is not None
                is_correct = parsed == label if is_parseable else None

                # Log sample
                sample = {
                    "checkpoint": checkpoint,
                    "epoch": epoch,
                    "batch": batch_idx,
                    "application_id": app_id,
                    "application_text": prompt[:self.text_truncate_length],
                    "ground_truth": label,
                    "prediction": output[:500],  # Truncate long outputs
                    "parsed_as": parsed,
                    "parseable": is_parseable,
                    "correct": is_correct
                }
                self._log_sample(sample)
                logged += 1

            except Exception as e:
                # Log error sample
                self._log_sample({
                    "checkpoint": checkpoint,
                    "epoch": epoch,
                    "batch": batch_idx,
                    "application_id": f"ERROR-{idx}",
                    "error": str(e),
                    "parseable": False,
                    "correct": None
                })

        return logged

    def _run_single_inference(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        device: str,
        max_new_tokens: int
    ) -> str:
        """Run inference on a single prompt."""
        try:
            import torch
        except ImportError:
            return "[TORCH_NOT_AVAILABLE]"

        model.eval()

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

        return response

    def log_samples_from_outputs(
        self,
        outputs: List[str],
        labels: List[str],
        prompts: List[str],
        epoch: int,
        batch_idx: int,
        application_ids: Optional[List[str]] = None
    ) -> int:
        """
        Log pre-computed outputs (no inference needed).
        Useful when outputs are already generated.

        Args:
            outputs: Model outputs
            labels: Ground truth labels
            prompts: Input prompts
            epoch: Current epoch
            batch_idx: Current batch index
            application_ids: Optional list of application IDs

        Returns:
            Number of samples logged
        """
        checkpoint = f"epoch_{epoch}_batch_{batch_idx}"

        # Sample random indices
        n_to_sample = min(self.n_samples, len(outputs))
        indices = random.sample(range(len(outputs)), n_to_sample)

        logged = 0
        for idx in indices:
            output = outputs[idx]
            label = labels[idx]
            prompt = prompts[idx] if idx < len(prompts) else ""
            app_id = application_ids[idx] if application_ids and idx < len(application_ids) else f"IDX-{idx:04d}"

            parsed = parse_prediction(output)
            is_parseable = parsed is not None
            is_correct = parsed == label if is_parseable else None

            sample = {
                "checkpoint": checkpoint,
                "epoch": epoch,
                "batch": batch_idx,
                "application_id": app_id,
                "application_text": prompt[:self.text_truncate_length],
                "ground_truth": label,
                "prediction": output[:500],
                "parsed_as": parsed,
                "parseable": is_parseable,
                "correct": is_correct
            }
            self._log_sample(sample)
            logged += 1

        return logged

    def get_log_path(self) -> str:
        """Return the path to the log file."""
        return str(self.log_path)

    def get_sample_count(self) -> int:
        """Return total number of samples logged."""
        return self._sample_count


if __name__ == "__main__":
    # Test the sample logger
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        logger = SampleLogger(output_dir=tmpdir, n_samples=3)

        # Test with pre-computed outputs
        test_outputs = [
            "DEFAULT",
            "NO_DEFAULT",
            "Based on the analysis, DEFAULT",
            "I cannot determine the outcome",
            "NO_DEFAULT because payment history is good"
        ]
        test_labels = ["DEFAULT", "NO_DEFAULT", "DEFAULT", "DEFAULT", "NO_DEFAULT"]
        test_prompts = [f"Application text {i}..." for i in range(5)]

        logged = logger.log_samples_from_outputs(
            outputs=test_outputs,
            labels=test_labels,
            prompts=test_prompts,
            epoch=0,
            batch_idx=10
        )

        print(f"Logged {logged} samples")
        print(f"Log file: {logger.get_log_path()}")

        # Print log contents
        with open(logger.get_log_path(), "r") as f:
            for line in f:
                data = json.loads(line)
                print(f"  {data['application_id']}: {data['prediction'][:30]}... "
                      f"(parseable={data['parseable']}, correct={data['correct']})")

        print("\nSampleLogger tests passed!")
