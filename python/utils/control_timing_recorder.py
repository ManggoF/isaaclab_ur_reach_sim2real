"""Export actual policy inference timings from a deployment run."""

import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns


class ControlTimingRecorder:
    SERIES = {
        "arm_policy": ("Arm policy", "tab:blue"),
        "safety_policy": ("Safety policy", "tab:orange"),
    }

    def __init__(self, output_dir: Path, control_period_s: float, mode: str, *, start_ns: int | None = None) -> None:
        self.control_period_ms = control_period_s * 1000.0
        self.mode = mode.replace("_", " ")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.csv_path = output_dir / f"control_timing_{stamp}_{mode}.csv"
        self.png_path = self.csv_path.with_suffix(".png")
        self._start_ns = perf_counter_ns() if start_ns is None else start_ns
        self._previous_start_ns: dict[str, int] = {}
        self._samples: list[tuple[float, str, str, float, float | None]] = []
        self._saved_plot: tuple[int, float | None] | None = None

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def last_time_s(self) -> float:
        return self._samples[-1][0] if self._samples else 0.0

    def record(self, operation: str, state: str, start_ns: int, end_ns: int) -> None:
        previous_start = self._previous_start_ns.get(operation)
        interval_ms = None if previous_start is None else (start_ns - previous_start) / 1e6
        self._previous_start_ns[operation] = start_ns
        self._samples.append((
            (start_ns - self._start_ns) / 1e9, operation, state,
            (end_ns - start_ns) / 1e6, interval_ms,
        ))

    def save(self, *, end_time_s: float | None = None) -> Path:
        """Write the CSV first so the samples survive a plotting failure."""
        plot = (self.sample_count, end_time_s)
        if self._saved_plot == plot:
            return self.png_path

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("time_s", "operation", "state", "duration_ms", "interval_ms"))
            writer.writerows(self._samples)

        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(11.0, 4.5))
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        axis.set_title(f"Policy Inference Interval ({self.mode})")
        axis.set_ylabel("Start-to-start interval (ms)")
        axis.set_ylim(0, max(50.0, 1.1 * self.control_period_ms))
        axis.set_xlabel("Elapsed run time (s)")
        if end_time_s is not None:
            axis.set_xlim(0., end_time_s)
        axis.grid(True, alpha=0.3)
        axis.axhline(
            self.control_period_ms, color="0.45", linestyle="--", linewidth=1.0,
            label=f"Configured period: {self.control_period_ms:.2f} ms",
        )

        try:
            has_intervals = False
            for operation, (label, color) in self.SERIES.items():
                samples = [(t, interval) for t, kind, _, _, interval in self._samples
                           if kind == operation and interval is not None]
                if not samples:
                    continue
                times, intervals = zip(*samples)
                observed_hz = 1000.0 * len(intervals) / sum(intervals)
                axis.plot(
                    times, intervals, ".", color=color, markersize=3, alpha=0.75,
                    label=f"{label} ({observed_hz:.2f} Hz average)",
                )
                has_intervals = True
            if not has_intervals:
                axis.text(0.5, 0.65, "At least two calls are needed per policy", transform=axis.transAxes, ha="center")
            axis.legend(loc="upper right")
            figure.tight_layout()
            figure.savefig(self.png_path, dpi=180)
        finally:
            figure.clear()
        self._saved_plot = plot
        return self.png_path
