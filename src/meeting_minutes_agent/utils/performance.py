"""Pipeline performance metrics tracking.

Tracks timing and memory usage for pipeline stages and the overall pipeline.

Usage::

    from meeting_minutes_agent.utils.performance import PerformanceTracker

    tracker = PerformanceTracker()
    with tracker.stage("denoise"):
        run_denoise()
    with tracker.stage("moss_raw"):
        run_transcription()
    metrics = tracker.get_metrics()
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import psutil

    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False


@dataclass
class StageMetrics:
    """Single-stage performance metrics."""

    name: str
    duration_s: float = 0.0
    memory_peak_mb: float = 0.0
    memory_start_mb: float = 0.0


@dataclass
class PipelineMetrics:
    """Complete pipeline performance metrics."""

    total_duration_s: float = 0.0
    stage_metrics: dict[str, StageMetrics] = field(default_factory=dict)
    memory_peak_mb: float = 0.0
    memory_start_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict for JSON output."""
        return {
            "total_duration_s": round(self.total_duration_s, 3),
            "memory_peak_mb": round(self.memory_peak_mb, 2),
            "memory_start_mb": round(self.memory_start_mb, 2),
            "stages": {
                name: {
                    "duration_s": round(m.duration_s, 3),
                    "memory_peak_mb": round(m.memory_peak_mb, 2),
                }
                for name, m in self.stage_metrics.items()
            },
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


class PerformanceTracker:
    """Track pipeline stage timing and memory usage.

    Supports context-manager based per-stage tracking and a top-level
    pipeline duration timer.
    """

    def __init__(self) -> None:
        self._start_time: float | None = None
        self._stage_metrics: dict[str, StageMetrics] = {}
        self._pipeline_metrics: PipelineMetrics | None = None

    # --------------------------------------------------------------
    # Pipeline-level timer
    # --------------------------------------------------------------

    def start(self) -> None:
        """Start the pipeline-level timer."""
        self._start_time = time.perf_counter()
        self._capture_memory()

    def stop(self) -> PipelineMetrics:
        """Stop the pipeline timer and return metrics."""
        if self._start_time is None:
            raise RuntimeError("PerformanceTracker.start() was not called")

        total_s = time.perf_counter() - self._start_time
        peak_mb = self._get_memory_mb()

        self._pipeline_metrics = PipelineMetrics(
            total_duration_s=total_s,
            stage_metrics=dict(self._stage_metrics),
            memory_peak_mb=peak_mb,
            memory_start_mb=self._stage_metrics.get(
                "_pipeline_start", StageMetrics(name="_pipeline_start")
            ).memory_start_mb,
        )
        return self._pipeline_metrics

    # --------------------------------------------------------------
    # Stage-level context manager
    # --------------------------------------------------------------

    def stage(self, name: str) -> _StageContext:
        """Return a context manager for tracking a single stage.

        Usage::

            with tracker.stage("denoise"):
                run_denoise()
        """
        return _StageContext(tracker=self, name=name)

    # --------------------------------------------------------------
    # Memory helpers
    # --------------------------------------------------------------

    def _get_memory_mb(self) -> float:
        """Get current process RSS memory in MB."""
        if _HAS_PSUTIL:
            proc = psutil.Process()
            return proc.memory_info().rss / (1024 * 1024)
        return 0.0

    def _capture_memory(self) -> None:
        """Record current memory as the start reference."""
        mem = self._get_memory_mb()
        if "_pipeline_start" not in self._stage_metrics:
            self._stage_metrics["_pipeline_start"] = StageMetrics(
                name="_pipeline_start",
                memory_start_mb=mem,
            )

    def get_metrics(self) -> PipelineMetrics:
        """Return current metrics (may be partial if pipeline not stopped)."""
        if self._pipeline_metrics is not None:
            return self._pipeline_metrics

        # Compute partial metrics
        total_s = 0.0
        if self._start_time is not None:
            total_s = time.perf_counter() - self._start_time

        peak_mb = self._get_memory_mb()
        start_mb = self._stage_metrics.get("_pipeline_start", StageMetrics(name="_pipeline_start")).memory_start_mb

        return PipelineMetrics(
            total_duration_s=total_s,
            stage_metrics=dict(self._stage_metrics),
            memory_peak_mb=peak_mb,
            memory_start_mb=start_mb,
        )

    def save(self, path: Path) -> None:
        """Save metrics to a JSON file."""
        metrics = self.get_metrics()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(metrics.to_json(), encoding="utf-8")


class _StageContext:
    """Internal context manager for stage tracking."""

    def __init__(self, tracker: PerformanceTracker, name: str) -> None:
        self._tracker = tracker
        self._name = name
        self._start: float | None = None
        self._start_mem: float = 0.0

    def __enter__(self) -> "_StageContext":
        self._start = time.perf_counter()
        self._start_mem = self._tracker._get_memory_mb()
        return self

    def __exit__(self, *exc: Any) -> None:
        assert self._start is not None
        duration = time.perf_counter() - self._start
        peak_mem = self._tracker._get_memory_mb()

        # Merge into existing stage metrics or create new
        if self._name in self._tracker._stage_metrics:
            existing = self._tracker._stage_metrics[self._name]
            existing.duration_s += duration
            existing.memory_peak_mb = max(existing.memory_peak_mb, peak_mem)
        else:
            self._tracker._stage_metrics[self._name] = StageMetrics(
                name=self._name,
                duration_s=duration,
                memory_peak_mb=peak_mem,
                memory_start_mb=self._start_mem,
            )


def format_duration(seconds: float) -> str:
    """Format seconds into human-readable duration.

    Examples:
        5.2 -> "5.2s"
        125.3 -> "2m 5s"
        3725.1 -> "1h 2m 5s"
    """
    if seconds < 60:
        return f"{seconds:.1f}s"

    minutes = int(seconds // 60)
    secs = seconds % 60

    if minutes < 60:
        return f"{minutes}m {secs:.0f}s"

    hours = minutes // 60
    mins = minutes % 60
    secs_part = secs
    return f"{hours}h {mins}m {secs_part:.0f}s"
