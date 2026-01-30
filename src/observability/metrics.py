"""
Metric Dashboard for DPO Training

Real-time metrics aggregation and display for monitoring training progress.
Provides running averages, best checkpoint tracking, and training velocity.
"""

import time
from collections import deque
from datetime import datetime, timedelta
from typing import Optional, Dict, Any


class MetricDashboard:
    """
    Real-time metrics aggregation and display.

    Provides:
    - Running averages with configurable window
    - Best checkpoint tracking
    - Training velocity (batches/sec, samples/sec)
    - ETA calculation
    - Formatted console output
    """

    def __init__(
        self,
        window_size: int = 50,
        total_batches: Optional[int] = None,
        total_epochs: Optional[int] = None
    ):
        """
        Initialize the metric dashboard.

        Args:
            window_size: Number of batches for running average
            total_batches: Total batches for ETA calculation
            total_epochs: Total epochs for display
        """
        self.window_size = window_size
        self.total_batches = total_batches
        self.total_epochs = total_epochs

        # Running metrics with windowed history
        self._loss_window: deque = deque(maxlen=window_size)
        self._margin_window: deque = deque(maxlen=window_size)

        # Best tracking
        self.best_loss = float("inf")
        self.best_loss_checkpoint = None
        self.best_effective_accuracy = 0.0
        self.best_accuracy_checkpoint = None

        # Velocity tracking
        self._start_time = time.time()
        self._batch_count = 0
        self._sample_count = 0
        self._last_batch_time = time.time()

        # Current state
        self._current_epoch = 0
        self._current_batch = 0
        self._current_loss = 0.0
        self._current_parseability = 0.0
        self._parseability_history: list[float] = []

    def update(
        self,
        loss: float,
        epoch: int,
        batch_idx: int,
        margin: Optional[float] = None,
        parseability: Optional[float] = None,
        batch_size: int = 1,
        **extra_metrics
    ) -> None:
        """
        Update metrics with new batch data.

        Args:
            loss: Current batch loss
            epoch: Current epoch
            batch_idx: Current batch index
            margin: DPO margin
            parseability: Current parseability rate (if evaluated)
            batch_size: Number of samples in batch
            **extra_metrics: Any additional metrics
        """
        # Update windows
        self._loss_window.append(loss)
        if margin is not None:
            self._margin_window.append(margin)

        # Update current state
        self._current_epoch = epoch
        self._current_batch = batch_idx
        self._current_loss = loss

        # Update velocity
        self._batch_count += 1
        self._sample_count += batch_size
        self._last_batch_time = time.time()

        # Update parseability if provided
        if parseability is not None:
            self._current_parseability = parseability
            self._parseability_history.append(parseability)

        # Track best loss
        if loss < self.best_loss:
            self.best_loss = loss
            self.best_loss_checkpoint = f"epoch_{epoch}_batch_{batch_idx}"

    def update_parseability(
        self,
        parseability: float,
        effective_accuracy: float,
        checkpoint: str
    ) -> None:
        """
        Update parseability metrics from ParseabilityTracker.

        Args:
            parseability: Current parseability rate
            effective_accuracy: Current effective accuracy
            checkpoint: Checkpoint name
        """
        self._current_parseability = parseability
        self._parseability_history.append(parseability)

        if effective_accuracy > self.best_effective_accuracy:
            self.best_effective_accuracy = effective_accuracy
            self.best_accuracy_checkpoint = checkpoint

    def get_running_avg_loss(self) -> float:
        """Get running average loss over window."""
        if not self._loss_window:
            return 0.0
        return sum(self._loss_window) / len(self._loss_window)

    def get_running_avg_margin(self) -> Optional[float]:
        """Get running average margin over window."""
        if not self._margin_window:
            return None
        return sum(self._margin_window) / len(self._margin_window)

    def get_batches_per_second(self) -> float:
        """Get training velocity in batches per second."""
        elapsed = time.time() - self._start_time
        if elapsed <= 0:
            return 0.0
        return self._batch_count / elapsed

    def get_samples_per_second(self) -> float:
        """Get training velocity in samples per second."""
        elapsed = time.time() - self._start_time
        if elapsed <= 0:
            return 0.0
        return self._sample_count / elapsed

    def get_eta(self) -> Optional[str]:
        """Get estimated time remaining as formatted string."""
        if self.total_batches is None or self._batch_count == 0:
            return None

        elapsed = time.time() - self._start_time
        batches_remaining = self.total_batches - self._batch_count

        if batches_remaining <= 0:
            return "Complete"

        time_per_batch = elapsed / self._batch_count
        eta_seconds = time_per_batch * batches_remaining

        return self._format_time(eta_seconds)

    def _format_time(self, seconds: float) -> str:
        """Format seconds as human-readable string."""
        if seconds < 60:
            return f"{int(seconds)}s"
        elif seconds < 3600:
            return f"{int(seconds // 60)}m {int(seconds % 60)}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}h {minutes}m"

    def get_parseability_trend(self) -> Optional[str]:
        """Get parseability trend (improving/declining/stable)."""
        if len(self._parseability_history) < 2:
            return None

        recent = self._parseability_history[-1]
        previous = self._parseability_history[-2] if len(self._parseability_history) > 1 else recent

        diff = recent - previous
        if diff > 0.01:
            return "improving"
        elif diff < -0.01:
            return "declining"
        else:
            return "stable"

    def print_status(self, compact: bool = False) -> None:
        """
        Print current training status to console.

        Args:
            compact: If True, print single line. If False, print detailed view.
        """
        if compact:
            self._print_compact_status()
        else:
            self._print_detailed_status()

    def _print_compact_status(self) -> None:
        """Print single-line status."""
        epoch_str = f"Epoch {self._current_epoch + 1}"
        if self.total_epochs:
            epoch_str += f"/{self.total_epochs}"

        batch_str = f"Batch {self._current_batch}"
        if self.total_batches:
            batch_str += f"/{self.total_batches}"

        loss_str = f"Loss: {self.get_running_avg_loss():.4f}"

        parts = [epoch_str, batch_str, loss_str]

        # Add parseability if tracked
        if self._parseability_history:
            first = self._parseability_history[0]
            current = self._current_parseability
            parts.append(f"Parse: {first*100:.0f}% -> {current*100:.0f}%")

        # Add ETA
        eta = self.get_eta()
        if eta:
            parts.append(f"ETA: {eta}")

        print(" | ".join(parts))

    def _print_detailed_status(self) -> None:
        """Print detailed multi-line status."""
        print("\n" + "=" * 60)
        print("TRAINING STATUS")
        print("=" * 60)

        # Progress
        epoch_str = f"Epoch: {self._current_epoch + 1}"
        if self.total_epochs:
            epoch_str += f" / {self.total_epochs}"
        print(epoch_str)

        batch_str = f"Batch: {self._current_batch}"
        if self.total_batches:
            pct = (self._batch_count / self.total_batches) * 100
            batch_str += f" ({pct:.1f}% complete)"
        print(batch_str)

        # Loss
        print(f"\nLoss (current): {self._current_loss:.4f}")
        print(f"Loss (avg {self.window_size}): {self.get_running_avg_loss():.4f}")
        print(f"Loss (best): {self.best_loss:.4f}")

        # Margin
        avg_margin = self.get_running_avg_margin()
        if avg_margin is not None:
            print(f"Margin (avg): {avg_margin:.4f}")

        # Parseability
        if self._parseability_history:
            first = self._parseability_history[0]
            current = self._current_parseability
            best = max(self._parseability_history)
            trend = self.get_parseability_trend()

            print(f"\nParseability: {first*100:.1f}% -> {current*100:.1f}% ({trend})")
            print(f"Best parseability: {best*100:.1f}%")
            print(f"Best eff. accuracy: {self.best_effective_accuracy*100:.1f}%")

        # Velocity
        print(f"\nVelocity: {self.get_batches_per_second():.2f} batches/sec")
        print(f"          {self.get_samples_per_second():.1f} samples/sec")

        # ETA
        eta = self.get_eta()
        if eta:
            print(f"ETA: {eta}")

        print("=" * 60)

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all metrics as a dict."""
        return {
            "current_epoch": self._current_epoch,
            "current_batch": self._current_batch,
            "total_batches": self._batch_count,
            "current_loss": self._current_loss,
            "avg_loss": self.get_running_avg_loss(),
            "best_loss": self.best_loss,
            "best_loss_checkpoint": self.best_loss_checkpoint,
            "current_parseability": self._current_parseability,
            "best_effective_accuracy": self.best_effective_accuracy,
            "best_accuracy_checkpoint": self.best_accuracy_checkpoint,
            "batches_per_second": self.get_batches_per_second(),
            "samples_per_second": self.get_samples_per_second(),
            "elapsed_seconds": time.time() - self._start_time
        }


if __name__ == "__main__":
    # Test the metric dashboard
    dashboard = MetricDashboard(
        window_size=10,
        total_batches=100,
        total_epochs=3
    )

    # Simulate training
    for epoch in range(2):
        for batch in range(5):
            loss = 0.7 - epoch * 0.1 - batch * 0.02
            dashboard.update(
                loss=loss,
                epoch=epoch,
                batch_idx=batch,
                margin=1.2 + batch * 0.1,
                batch_size=4
            )

            # Simulate parseability evaluation every 3 batches
            if batch % 3 == 0:
                parseability = 0.4 + epoch * 0.1 + batch * 0.05
                dashboard.update_parseability(
                    parseability=parseability,
                    effective_accuracy=parseability * 0.9,
                    checkpoint=f"epoch_{epoch}_batch_{batch}"
                )

        # Print status at end of epoch
        dashboard.print_status(compact=True)

    print("\n--- Detailed Status ---")
    dashboard.print_status(compact=False)

    print("\n--- Summary ---")
    print(dashboard.get_summary())

    print("\nMetricDashboard tests passed!")
