"""
Training Logger for DPO Training

Structured logging of all training events to JSONL format.
Captures batch-level metrics, epoch summaries, and GPU usage.
Append-only for crash recovery and auditability.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any


def _get_gpu_memory_mb() -> Optional[int]:
    """Get current GPU memory usage in MB. Returns None if unavailable."""
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.memory_allocated() / (1024 * 1024))
    except Exception:
        pass
    return None


class TrainingLogger:
    """
    Structured logging of training events to JSONL.

    Captures:
    - Batch-level metrics (loss, logprobs, margin)
    - Epoch summaries (avg/min/max loss)
    - GPU memory usage
    - Timestamps for every event

    Output: JSONL file with one event per line
    """

    def __init__(self, output_dir: str = "logs/", filename: str = "training_events.jsonl"):
        """
        Initialize the training logger.

        Args:
            output_dir: Directory to save log files
            filename: Name of the JSONL log file
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / filename

        # Epoch tracking for summaries
        self._epoch_losses: list[float] = []
        self._current_epoch: int = 0

        # Log initialization
        self._log_event({
            "event_type": "init",
            "message": "Training logger initialized",
            "log_path": str(self.log_path)
        })

    def _log_event(self, event: Dict[str, Any]) -> None:
        """Write a single event to the log file (append-only)."""
        event["timestamp"] = datetime.now().isoformat()

        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
        except Exception as e:
            # Fail-safe: print error but don't crash training
            print(f"[TrainingLogger] Warning: Failed to write log: {e}")

    def log_batch(
        self,
        epoch: int,
        batch_idx: int,
        loss: float,
        margin: Optional[float] = None,
        policy_chosen_logprobs: Optional[float] = None,
        policy_rejected_logprobs: Optional[float] = None,
        ref_chosen_logprobs: Optional[float] = None,
        ref_rejected_logprobs: Optional[float] = None,
        learning_rate: Optional[float] = None,
        batch_size: Optional[int] = None,
        **extra_metrics
    ) -> None:
        """
        Log metrics for a single training batch.

        Args:
            epoch: Current epoch number
            batch_idx: Batch index within epoch
            loss: DPO loss value
            margin: DPO margin (policy_logratios - ref_logratios)
            policy_chosen_logprobs: Log probs of chosen under policy
            policy_rejected_logprobs: Log probs of rejected under policy
            ref_chosen_logprobs: Log probs of chosen under reference
            ref_rejected_logprobs: Log probs of rejected under reference
            learning_rate: Current learning rate
            batch_size: Number of samples in batch
            **extra_metrics: Any additional metrics to log
        """
        # Track for epoch summary
        if epoch != self._current_epoch:
            if self._epoch_losses:
                self._log_epoch_summary()
            self._current_epoch = epoch
            self._epoch_losses = []

        self._epoch_losses.append(loss)

        event = {
            "event_type": "batch",
            "epoch": epoch,
            "batch": batch_idx,
            "loss": round(loss, 6),
        }

        # Add optional metrics if provided
        if margin is not None:
            event["margin"] = round(margin, 6)
        if policy_chosen_logprobs is not None:
            event["policy_chosen_logprobs"] = round(policy_chosen_logprobs, 6)
        if policy_rejected_logprobs is not None:
            event["policy_rejected_logprobs"] = round(policy_rejected_logprobs, 6)
        if ref_chosen_logprobs is not None:
            event["ref_chosen_logprobs"] = round(ref_chosen_logprobs, 6)
        if ref_rejected_logprobs is not None:
            event["ref_rejected_logprobs"] = round(ref_rejected_logprobs, 6)
        if learning_rate is not None:
            event["learning_rate"] = learning_rate
        if batch_size is not None:
            event["batch_size"] = batch_size

        # GPU memory
        gpu_mem = _get_gpu_memory_mb()
        if gpu_mem is not None:
            event["gpu_memory_mb"] = gpu_mem

        # Extra metrics
        event.update(extra_metrics)

        self._log_event(event)

    def _log_epoch_summary(self) -> None:
        """Log summary statistics for the completed epoch."""
        if not self._epoch_losses:
            return

        event = {
            "event_type": "epoch_summary",
            "epoch": self._current_epoch,
            "batches": len(self._epoch_losses),
            "avg_loss": round(sum(self._epoch_losses) / len(self._epoch_losses), 6),
            "min_loss": round(min(self._epoch_losses), 6),
            "max_loss": round(max(self._epoch_losses), 6),
        }

        gpu_mem = _get_gpu_memory_mb()
        if gpu_mem is not None:
            event["gpu_memory_mb"] = gpu_mem

        self._log_event(event)

    def log_epoch_end(self, epoch: int) -> None:
        """
        Manually trigger epoch summary logging.
        Call this at the end of each epoch.
        """
        if epoch == self._current_epoch and self._epoch_losses:
            self._log_epoch_summary()
            self._epoch_losses = []

    def log_checkpoint(
        self,
        epoch: int,
        batch_idx: int,
        checkpoint_path: str,
        metrics: Optional[Dict[str, float]] = None
    ) -> None:
        """Log a model checkpoint save event."""
        event = {
            "event_type": "checkpoint",
            "epoch": epoch,
            "batch": batch_idx,
            "checkpoint_path": checkpoint_path,
        }
        if metrics:
            event["metrics"] = metrics

        self._log_event(event)

    def log_error(self, message: str, error_type: str = "error", **details) -> None:
        """Log an error or warning event."""
        event = {
            "event_type": error_type,
            "message": message,
            **details
        }
        self._log_event(event)

    def log_training_complete(
        self,
        total_epochs: int,
        total_batches: int,
        final_loss: float,
        training_time_seconds: Optional[float] = None
    ) -> None:
        """Log training completion."""
        # Log final epoch summary if pending
        if self._epoch_losses:
            self._log_epoch_summary()

        event = {
            "event_type": "training_complete",
            "total_epochs": total_epochs,
            "total_batches": total_batches,
            "final_loss": round(final_loss, 6),
        }
        if training_time_seconds is not None:
            event["training_time_seconds"] = round(training_time_seconds, 2)

        self._log_event(event)

    def get_log_path(self) -> str:
        """Return the path to the log file."""
        return str(self.log_path)


if __name__ == "__main__":
    # Test the training logger
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        logger = TrainingLogger(output_dir=tmpdir)

        # Simulate training
        for epoch in range(2):
            for batch in range(3):
                logger.log_batch(
                    epoch=epoch,
                    batch_idx=batch,
                    loss=0.7 - epoch * 0.1 - batch * 0.01,
                    margin=1.2 + batch * 0.1,
                    policy_chosen_logprobs=-2.5,
                    policy_rejected_logprobs=-3.5
                )
            logger.log_epoch_end(epoch)

        logger.log_training_complete(
            total_epochs=2,
            total_batches=6,
            final_loss=0.57
        )

        # Print log contents
        print(f"Log file: {logger.get_log_path()}")
        with open(logger.get_log_path(), "r") as f:
            for line in f:
                print(line.strip())

        print("\nTrainingLogger tests passed!")
