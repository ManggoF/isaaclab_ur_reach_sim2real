"""Export actual policy inference timings from a deployment run."""

import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns


class ControlTimingRecorder:
    SERIES_COLORS = {
        "arm_policy": "tab:blue",
        "safety_policy": "tab:orange",
    }

    def __init__(
        self, output_dir: Path, *, mode: str | None = None, start_ns: int | None = None,
    ) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        suffix = f"_{mode}" if mode else ""
        self.csv_path = output_dir / f"control_timing_{stamp}{suffix}.csv"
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
        axis.set_ylabel("Inference time (ms)")
        axis.set_xlabel("Time (s)")
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        if end_time_s is not None:
            axis.set_xlim(0., end_time_s)
        axis.grid(True, alpha=0.3)

        try:
            for operation, color in self.SERIES_COLORS.items():
                samples = [(t, duration_ms) for t, kind, _, duration_ms, _ in self._samples
                           if kind == operation]
                if not samples:
                    continue
                times, durations_ms = zip(*samples)
                axis.plot(
                    times, durations_ms, color=color, linestyle="-", linewidth=1.2, alpha=0.75,
                )
            axis.set_ylim(bottom=0.)
            if not axis.lines:
                axis.text(0.5, 0.65, "No inference samples", transform=axis.transAxes, ha="center")
            figure.tight_layout()
            figure.savefig(self.png_path, dpi=180)
        finally:
            figure.clear()
        self._saved_plot = plot
        return self.png_path
