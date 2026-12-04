# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software without
#    specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
# ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Export measured poses with the MARL-cur pose_curve.py definitions and layout."""

import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.spatial.transform import Rotation


Pose = tuple[np.ndarray, np.ndarray]  # Position in metres, quaternion ordered wxyz.
MISSING_POSE = (float("nan"),) * 7


class MouthSpoonPoseRecorder:
    def __init__(
        self, output_dir: Path, mode: str | None = None, *, start_ns: int, sample_period_s: float,
    ) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        suffix = f"_{mode}" if mode else ""
        self.csv_path = output_dir / f"mouth_spoon_pose_{stamp}{suffix}.csv"
        self.png_path = self.csv_path.with_suffix(".png")
        self._start_ns = start_ns
        self._period_ns = round(sample_period_s * 1e9)
        self._next_sample_ns = start_ns
        self._times: list[float] = []
        self._samples: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
        self._closed = False
        self._saved = False

    @property
    def last_time_s(self) -> float:
        return self._times[-1] if self._times else 0.

    def sample_time_ns(self) -> int | None:
        if self._closed:
            return None
        now_ns = perf_counter_ns()
        if now_ns < self._next_sample_ns:
            return None
        self._next_sample_ns = now_ns + self._period_ns
        return now_ns

    def record(self, time_ns: int, mouth: Pose | None, spoon: Pose | None) -> None:
        if self._closed:
            return
        mouth_values = self._pose_values(mouth)
        spoon_values = self._pose_values(spoon)
        if self._samples or mouth_values is not MISSING_POSE or spoon_values is not MISSING_POSE:
            self._times.append((time_ns - self._start_ns) / 1e9)
            self._samples.append((spoon_values, mouth_values))

    @staticmethod
    def _pose_values(pose: Pose | None) -> tuple[float, ...]:
        if pose is None:
            return MISSING_POSE
        position, quat_wxyz = pose
        if not (np.all(np.isfinite(position)) and np.all(np.isfinite(quat_wxyz))):
            return MISSING_POSE
        norm = np.linalg.norm(quat_wxyz)
        if norm < 1e-6:
            return MISSING_POSE
        return (*position.tolist(), *(quat_wxyz / norm).tolist())

    def close(self, *, outcome: str) -> Path | None:
        self._closed = True
        if not self._samples:
            return None
        if self._saved:
            return self.png_path

        poses = np.asarray(self._samples)
        positions, quats = poses[:, :, :3], poses[:, :, 3:]
        rotations = np.full_like(positions, np.nan)
        directions = np.full_like(positions, np.nan)
        heading = np.full_like(positions[:, :, 0], np.nan)
        yaw_delta = np.full_like(heading, np.nan)
        mouth_turn = np.full(len(poses), np.nan)
        for body_idx, local_z in enumerate(((0., 0., 1.), (0., 0., -1.))):
            valid = np.isfinite(quats[:, body_idx]).all(axis=-1)
            frames = np.flatnonzero(valid)
            if not frames.size:
                continue
            orientation = Rotation.from_quat(quats[valid, body_idx][:, [1, 2, 3, 0]])
            rotations[valid, body_idx] = np.rad2deg((orientation * orientation[0].inv()).as_rotvec())
            axis = orientation.apply(local_z)
            directions[valid, body_idx] = axis
            horizontal = np.linalg.norm(axis[:, :2], axis=-1) > 1e-6
            x, y = axis[horizontal, :2].T
            angles = np.rad2deg(np.arctan2(y, x))
            if angles.size:
                first = 180. - (180. - angles[0]) % 360.
                increments = (np.diff(angles) + 180.) % 360. - 180.
                heading[frames[horizontal], body_idx] = first + np.r_[0., increments.cumsum()]
                yaw_delta[:, body_idx] = (heading[:, body_idx] - heading[frames[0], body_idx] + 180.) % 360. - 180.
            if body_idx == 1:
                sine = np.linalg.norm(np.cross(axis[0], axis), axis=-1)
                cosine = axis @ axis[0]
                mouth_turn[valid] = np.rad2deg(np.arctan2(sine, cosine))

        fields = ["step", "time_s", "env_id", "episode_outcome"]
        for body in ("spoon", "mouth"):
            fields.extend(f"{body}_{axis}_m" for axis in "xyz")
            fields.extend(f"{body}_q{axis}" for axis in "wxyz")
            fields.extend(f"{body}_rotvec_{axis}_deg" for axis in "xyz")
        fields.extend(f"mouth_open_dir_{axis}" for axis in "xyz")
        fields.extend(("mouth_open_turn_deg", "spoon_yaw_delta_z_deg", "mouth_yaw_delta_z_deg",
                       "spoon_heading_base_z_deg", "mouth_heading_base_z_deg", "frame_id"))
        pose_data = np.concatenate((positions, quats, rotations), axis=-1).reshape(len(poses), -1)
        data = np.column_stack((pose_data, directions[:, 1], mouth_turn, yaw_delta, heading))
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(
                (step, time_s, "", outcome, *values, "UR5/base_link")
                for step, (time_s, values) in enumerate(zip(self._times, data.tolist(), strict=True))
            )
        self._plot(self._times, positions, directions[:, 1], heading, outcome, self.png_path)
        self._saved = True
        return self.png_path

    @staticmethod
    def _plot(times, positions, mouth_open_dir, heading_deg, outcome, png_path: Path) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MultipleLocator

        fig = Figure(figsize=(9.5, 6.4))
        FigureCanvasAgg(fig)
        projections, (distance_ax, angle_ax) = fig.subplots(2, 2, sharex="row")
        styles = (("#0072B2", "-", "Spoon center"), ("#D55E00", "--", "Mouth center"))
        mouth_color = styles[1][0]
        opening_arrows = ((0, 0.45, "Opening direction at start"), (-1, 1.0, "Opening direction at end"))
        valid_positions = np.isfinite(positions).all(axis=-1)
        arrow_length = max(0.12 * np.ptp(positions[valid_positions], axis=0).max(), 0.01)
        mouth_frames = np.flatnonzero(valid_positions[:, 1])

        for ax, vertical, axis_name in zip(projections, (0, 2), ("X", "Z"), strict=True):
            for body_idx, (color, line, _) in enumerate(styles):
                horizontal = positions[:, body_idx, 1]
                vertical_values = positions[:, body_idx, vertical]
                ax.plot(horizontal, vertical_values, color=color, linestyle=line, linewidth=1.8)
                frames = np.flatnonzero(valid_positions[:, body_idx])
                if frames.size:
                    ax.plot(horizontal[frames[0]], vertical_values[frames[0]], "o", color=color, mfc="white", ms=6, zorder=4)
                    ax.plot(horizontal[frames[-1]], vertical_values[frames[-1]], "s", color=color, ms=3, zorder=5)
            if mouth_frames.size:
                for endpoint, alpha, _ in opening_arrows:
                    step = mouth_frames[endpoint]
                    center = positions[step, 1, [1, vertical]]
                    offset = arrow_length * mouth_open_dir[step, [1, vertical]]
                    if np.linalg.norm(offset) > 1e-6:
                        ax.quiver(
                            *center, *offset, angles="xy", scale_units="xy", scale=1,
                            color=mouth_color, alpha=alpha, width=0.009, zorder=3,
                        )
                        ax.update_datalim(np.stack((center, center + offset)))
            ax.margins(x=0.12, y=0.08)
            ax.set_title(f"Y–{axis_name} trajectory", loc="left")
            ax.set(xlabel="Y (m)", ylabel=f"{axis_name} (m)")
            ax.set_aspect("equal", adjustable="datalim")

        distance_cm = 100 * np.linalg.norm(positions[:, 0] - positions[:, 1], axis=-1)
        distance_ax.plot(times, distance_cm, color="#334155", linewidth=1.8)
        distance_ax.set_title("Spoon-to-mouth distance", loc="left", pad=20)
        distance_ax.set(xlabel="Time (s)", ylabel="Distance (cm)", ylim=(0, None))

        angle_ax.plot(times, heading_deg[:, 0], color=styles[0][0], linewidth=1.8, label="Spoon +Z axis in XY")
        angle_ax.plot(
            times, heading_deg[:, 1], color=mouth_color, linestyle="--", linewidth=1.8, label="Mouth opening axis in XY",
        )
        angle_ax.set_title("Angle from base +X", loc="left", pad=20)
        angle_ax.set(xlabel="Time (s)", ylabel="Angle (deg)")
        angle_ax.legend(
            loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2, frameon=False,
            borderaxespad=0, fontsize=7.5, columnspacing=1.1,
        )
        angle_ax.axhline(0, color="#94a3b8", linewidth=0.7, zorder=0)
        angle_ax.yaxis.set_major_locator(MultipleLocator(45))
        angle_ax.set_ylim(top=max(185, angle_ax.get_ylim()[1]))

        for ax in (*projections, distance_ax, angle_ax):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.2)
        handles = [Line2D([], [], color=color, linestyle=line, label=label) for color, line, label in styles]
        handles.extend((
            Line2D([], [], color="#334155", marker="o", mfc="white", linestyle="none", label="Start position"),
            Line2D([], [], color="#334155", marker="s", ms=4, linestyle="none", label="End position"),
        ))
        handles.extend(
            Line2D([], [], color=mouth_color, alpha=alpha, marker=r"$\rightarrow$",
                   ms=16, linestyle="none", label=label)
            for _, alpha, label in opening_arrows
        )
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
        if outcome != "incomplete":
            fig.suptitle("Success" if outcome == "success" else "Failure", y=0.97, fontsize=15)
        fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.19, hspace=0.67, wspace=0.29)

        # Expand the shared Y range so the equal-scale projections show both endpoints and direction arrows.
        x_min, x_max = projections[0].get_xlim()
        view_width = x_max - x_min
        for ax in projections:
            box = ax.get_position(original=True)
            y_min, y_max = ax.get_ylim()
            box_aspect = (box.width * fig.get_figwidth()) / (box.height * fig.get_figheight())
            view_width = max(view_width, (y_max - y_min) * box_aspect)
        x_mid = (x_min + x_max) / 2
        projections[0].set_xlim(x_mid - view_width / 2, x_mid + view_width / 2)
        fig.savefig(png_path, dpi=200)
