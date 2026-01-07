"""Training Logger for Mini-RL framework.

Provides comprehensive logging functionality including:
- Scalar metrics (loss, accuracy, rewards, learning rate)
- Hyperparameters and configuration
- Model parameter statistics (gradients, weights)
- Training events and checkpoints
"""

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn


@dataclass
class LogEntry:
    """Single log entry."""
    step: int
    timestamp: float
    tag: str
    value: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "timestamp": self.timestamp,
            "tag": self.tag,
            "value": self.value
        }


@dataclass
class HistogramEntry:
    """Histogram log entry for parameter distributions."""
    step: int
    timestamp: float
    tag: str
    min: float
    max: float
    mean: float
    std: float
    num_elements: int
    histogram: List[int]  # Binned counts
    bin_edges: List[float]  # Bin edges

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "timestamp": self.timestamp,
            "tag": self.tag,
            "min": self.min,
            "max": self.max,
            "mean": self.mean,
            "std": self.std,
            "num_elements": self.num_elements,
            "histogram": self.histogram,
            "bin_edges": self.bin_edges
        }


class TrainingLogger:
    """Logger for training metrics and model statistics."""

    def __init__(
        self,
        log_dir: str,
        experiment_name: Optional[str] = None,
        flush_every: int = 10
    ):
        """
        Initialize training logger.

        Args:
            log_dir: Base directory for logs
            experiment_name: Name for this experiment (auto-generated if None)
            flush_every: Flush to disk every N entries
        """
        # Generate experiment name with timestamp
        if experiment_name is None:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.flush_every = flush_every
        self.start_time = time.time()

        # Buffered entries
        self._scalar_buffer: List[LogEntry] = []
        self._histogram_buffer: List[HistogramEntry] = []
        self._entry_count = 0

        # Metadata
        self._config: Dict[str, Any] = {}
        self._tags: set = set()

        # File paths
        self._scalars_file = self.log_dir / "scalars.jsonl"
        self._histograms_file = self.log_dir / "histograms.jsonl"
        self._config_file = self.log_dir / "config.json"
        self._metadata_file = self.log_dir / "metadata.json"

        # Initialize metadata
        self._save_metadata()

        print(f"Logging to: {self.log_dir}")

    def _save_metadata(self):
        """Save experiment metadata."""
        metadata = {
            "experiment_name": self.experiment_name,
            "start_time": self.start_time,
            "start_datetime": datetime.fromtimestamp(self.start_time).isoformat(),
            "tags": list(self._tags)
        }
        with open(self._metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

    def log_config(self, config: Any):
        """
        Log training configuration.

        Args:
            config: Configuration object (dataclass or dict)
        """
        if hasattr(config, "__dataclass_fields__"):
            config_dict = asdict(config)
        elif isinstance(config, dict):
            config_dict = config
        else:
            config_dict = {"config": str(config)}

        self._config.update(config_dict)

        with open(self._config_file, "w") as f:
            json.dump(self._config, f, indent=2, default=str)

    def log_scalar(
        self,
        tag: str,
        value: float,
        step: int
    ):
        """
        Log a scalar metric.

        Args:
            tag: Metric name (e.g., "train/loss", "eval/accuracy")
            value: Metric value
            step: Global training step
        """
        entry = LogEntry(
            step=step,
            timestamp=time.time() - self.start_time,
            tag=tag,
            value=float(value)
        )

        self._scalar_buffer.append(entry)
        self._tags.add(tag)
        self._entry_count += 1

        if self._entry_count >= self.flush_every:
            self.flush()

    def log_scalars(
        self,
        main_tag: str,
        tag_scalar_dict: Dict[str, float],
        step: int
    ):
        """
        Log multiple related scalars.

        Args:
            main_tag: Main tag prefix (e.g., "train")
            tag_scalar_dict: Dictionary of tag -> value
            step: Global training step
        """
        for tag, value in tag_scalar_dict.items():
            full_tag = f"{main_tag}/{tag}"
            self.log_scalar(full_tag, value, step)

    def log_histogram(
        self,
        tag: str,
        values: torch.Tensor,
        step: int,
        num_bins: int = 30
    ):
        """
        Log a histogram of values.

        Args:
            tag: Histogram name (e.g., "params/layer1.weight")
            values: Tensor of values
            step: Global training step
            num_bins: Number of histogram bins
        """
        values = values.detach().cpu().float().flatten()

        if values.numel() == 0:
            return

        # Compute statistics
        v_min = values.min().item()
        v_max = values.max().item()
        v_mean = values.mean().item()
        v_std = values.std().item() if values.numel() > 1 else 0.0

        # Compute histogram
        if v_min == v_max:
            # All same value
            histogram = [values.numel()]
            bin_edges = [v_min, v_max]
        else:
            histogram = torch.histc(values, bins=num_bins, min=v_min, max=v_max)
            histogram = histogram.int().tolist()
            bin_edges = torch.linspace(v_min, v_max, num_bins + 1).tolist()

        entry = HistogramEntry(
            step=step,
            timestamp=time.time() - self.start_time,
            tag=tag,
            min=v_min,
            max=v_max,
            mean=v_mean,
            std=v_std,
            num_elements=values.numel(),
            histogram=histogram,
            bin_edges=bin_edges
        )

        self._histogram_buffer.append(entry)
        self._tags.add(tag)

    def log_model_params(
        self,
        model: nn.Module,
        step: int,
        log_gradients: bool = True,
        log_weights: bool = False
    ):
        """
        Log model parameter statistics.

        Args:
            model: PyTorch model
            step: Global training step
            log_gradients: Whether to log gradient histograms
            log_weights: Whether to log weight histograms
        """
        for name, param in model.named_parameters():
            if param.requires_grad:
                # Log gradient statistics
                if log_gradients and param.grad is not None:
                    grad = param.grad
                    self.log_scalar(f"gradients/{name}/norm", grad.norm().item(), step)
                    self.log_histogram(f"gradients/{name}", grad, step)

                # Log weight statistics
                if log_weights:
                    self.log_scalar(f"weights/{name}/norm", param.data.norm().item(), step)
                    self.log_histogram(f"weights/{name}", param.data, step)

    def log_gradient_norm(self, model: nn.Module, step: int):
        """
        Log total gradient norm.

        Args:
            model: PyTorch model
            step: Global training step
        """
        total_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                total_norm += param.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5
        self.log_scalar("train/gradient_norm", total_norm, step)

    def log_learning_rate(self, optimizer: torch.optim.Optimizer, step: int):
        """
        Log learning rate from optimizer.

        Args:
            optimizer: PyTorch optimizer
            step: Global training step
        """
        for i, param_group in enumerate(optimizer.param_groups):
            tag = "train/lr" if len(optimizer.param_groups) == 1 else f"train/lr_group{i}"
            self.log_scalar(tag, param_group["lr"], step)

    def log_epoch(self, epoch: int, metrics: Dict[str, float], step: int):
        """
        Log epoch-level metrics.

        Args:
            epoch: Current epoch number
            metrics: Dictionary of metric name -> value
            step: Global training step
        """
        self.log_scalar("epoch", epoch, step)
        for name, value in metrics.items():
            self.log_scalar(f"epoch/{name}", value, step)

    def flush(self):
        """Flush buffered entries to disk."""
        # Flush scalars
        if self._scalar_buffer:
            with open(self._scalars_file, "a") as f:
                for entry in self._scalar_buffer:
                    f.write(json.dumps(entry.to_dict()) + "\n")
            self._scalar_buffer = []

        # Flush histograms
        if self._histogram_buffer:
            with open(self._histograms_file, "a") as f:
                for entry in self._histogram_buffer:
                    f.write(json.dumps(entry.to_dict()) + "\n")
            self._histogram_buffer = []

        # Update metadata
        self._save_metadata()

        self._entry_count = 0

    def close(self):
        """Close logger and flush remaining entries."""
        self.flush()

        # Save final metadata
        metadata = {
            "experiment_name": self.experiment_name,
            "start_time": self.start_time,
            "end_time": time.time(),
            "start_datetime": datetime.fromtimestamp(self.start_time).isoformat(),
            "end_datetime": datetime.now().isoformat(),
            "duration_seconds": time.time() - self.start_time,
            "tags": list(self._tags)
        }
        with open(self._metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"Logger closed. Logs saved to: {self.log_dir}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class LogReader:
    """Reader for training logs."""

    def __init__(self, log_dir: str):
        """
        Initialize log reader.

        Args:
            log_dir: Directory containing logs
        """
        self.log_dir = Path(log_dir)

        if not self.log_dir.exists():
            raise ValueError(f"Log directory not found: {log_dir}")

    def list_experiments(self) -> List[str]:
        """List all experiments in the log directory."""
        experiments = []
        for path in self.log_dir.iterdir():
            if path.is_dir() and (path / "metadata.json").exists():
                experiments.append(path.name)
        return sorted(experiments)

    def get_metadata(self, experiment: str) -> Dict[str, Any]:
        """Get experiment metadata."""
        metadata_file = self.log_dir / experiment / "metadata.json"
        with open(metadata_file) as f:
            return json.load(f)

    def get_config(self, experiment: str) -> Dict[str, Any]:
        """Get experiment configuration."""
        config_file = self.log_dir / experiment / "config.json"
        if config_file.exists():
            with open(config_file) as f:
                return json.load(f)
        return {}

    def get_scalars(
        self,
        experiment: str,
        tags: Optional[List[str]] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get scalar logs for an experiment.

        Args:
            experiment: Experiment name
            tags: Optional list of tags to filter (None = all)

        Returns:
            Dictionary of tag -> list of {step, timestamp, value}
        """
        scalars_file = self.log_dir / experiment / "scalars.jsonl"

        if not scalars_file.exists():
            return {}

        result: Dict[str, List[Dict[str, Any]]] = {}

        with open(scalars_file) as f:
            for line in f:
                entry = json.loads(line.strip())
                tag = entry["tag"]

                if tags is not None and tag not in tags:
                    continue

                if tag not in result:
                    result[tag] = []

                result[tag].append({
                    "step": entry["step"],
                    "timestamp": entry["timestamp"],
                    "value": entry["value"]
                })

        return result

    def get_histograms(
        self,
        experiment: str,
        tags: Optional[List[str]] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get histogram logs for an experiment.

        Args:
            experiment: Experiment name
            tags: Optional list of tags to filter

        Returns:
            Dictionary of tag -> list of histogram entries
        """
        histograms_file = self.log_dir / experiment / "histograms.jsonl"

        if not histograms_file.exists():
            return {}

        result: Dict[str, List[Dict[str, Any]]] = {}

        with open(histograms_file) as f:
            for line in f:
                entry = json.loads(line.strip())
                tag = entry["tag"]

                if tags is not None and tag not in tags:
                    continue

                if tag not in result:
                    result[tag] = []

                result[tag].append(entry)

        return result

    def get_scalar_tags(self, experiment: str) -> List[str]:
        """Get all scalar tags for an experiment."""
        scalars = self.get_scalars(experiment)
        return sorted(scalars.keys())

    def get_histogram_tags(self, experiment: str) -> List[str]:
        """Get all histogram tags for an experiment."""
        histograms = self.get_histograms(experiment)
        return sorted(histograms.keys())


def create_logger(
    log_dir: str = "logs",
    experiment_name: Optional[str] = None,
    enabled: bool = True
) -> Optional[TrainingLogger]:
    """
    Factory function to create a logger.

    Args:
        log_dir: Base directory for logs
        experiment_name: Optional experiment name
        enabled: Whether logging is enabled

    Returns:
        TrainingLogger if enabled, else None
    """
    if not enabled:
        return None
    return TrainingLogger(log_dir, experiment_name)
