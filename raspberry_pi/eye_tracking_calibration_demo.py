"""Standalone Raspberry Pi eye-tracking calibration and diagnostic plot.

ESC: exit calibration. After a graph appears, close the graph window to continue.
Requires picamera2, opencv-python (or system OpenCV), gaze_tracking,
matplotlib, and numpy.

Important: GazeTracking.pupil_*_coords() returns pupil locations in the
library's eye-image coordinates, NOT normalized gaze direction. This demo
preserves the coordinates used in the original prototype. See notes below.
"""

import csv
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from picamera2 import Picamera2
from gaze_tracking import GazeTracking

ADJUSTMENT_SECONDS = 2.0
RECORDING_SECONDS = 3.0
PREPARATION_SECONDS = 4.0
# Heuristic only: require the mean +/- this many SDs to be separated
# on at least one axis, for each pair of gaze directions in each eye.
SEPARATION_SIGMAS = 1.0
OUTPUT_DIR = Path(__file__).resolve().parent / "calibration_results"
GAZE_TARGETS = {
    "center": "the CENTER of the book",
    "right": "beyond the book's UPPER-RIGHT corner",
    "left": "beyond the book's UPPER-LEFT corner",
}
COLORS = {"center": "tab:green", "right": "tab:blue", "left": "tab:orange"}


class CalibrationAborted(Exception):
    """Raised when the user presses Escape."""


def display_instruction(frame, text, secondary=None):
    """Add a readable instruction at the top of the video preview."""
    cv2.putText(frame, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.64, (255, 255, 255), 2, cv2.LINE_AA)
    if secondary:
        cv2.putText(frame, secondary, (15, 67), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (255, 255, 255), 2, cv2.LINE_AA)


def preview(camera, title, instruction, seconds, secondary=None):
    """Show camera preview for a fixed duration; ESC aborts all calibration."""
    end_time = time.monotonic() + seconds
    while time.monotonic() < end_time:
        frame = camera.capture_array()
        display_instruction(frame, instruction, secondary)
        cv2.imshow(title, frame)
        if (cv2.waitKey(1) & 0xFF) == 27:
            raise CalibrationAborted()


def record_position(region, gaze, camera):
    """Record ALL valid (x, y) coordinates for BOTH pupils for 3 seconds.

    Returns {'left': ndarray(N, 2), 'right': ndarray(N, 2)}.
    Only samples in which both pupils are detected and neither is blinking
    are included. The two arrays therefore correspond frame-by-frame.
    """
    target = GAZE_TARGETS[region]
    preview(camera, "Eye tracking calibration", "Move your gaze to " + target,
            ADJUSTMENT_SECONDS, "Adjustment period: 2 seconds | ESC to stop")

    left_samples = []
    right_samples = []
    end_time = time.monotonic() + RECORDING_SECONDS

    while time.monotonic() < end_time:
        frame = camera.capture_array()
        gaze.refresh(frame)
        annotated = gaze.annotated_frame()

        if gaze.is_blinking():
            status = "Blink detected (sample skipped)"
        else:
            left = gaze.pupil_left_coords()
            right = gaze.pupil_right_coords()
            if left is not None and right is not None:
                left_samples.append((float(left[0]), float(left[1])))
                right_samples.append((float(right[0]), float(right[1])))
                status = f"Recording {region.upper()} | valid samples: {len(left_samples)}"
            else:
                status = "Pupil not detected (sample skipped)"

        display_instruction(annotated, "Keep looking toward " + target, status)
        cv2.imshow("Eye tracking calibration", annotated)
        if (cv2.waitKey(1) & 0xFF) == 27:
            raise CalibrationAborted()
        # Do not sleep here: camera capture + gaze detection already take time.

    return {
        "left": np.asarray(left_samples, dtype=float).reshape(-1, 2),
        "right": np.asarray(right_samples, dtype=float).reshape(-1, 2),
    }


def summarize(samples):
    """Calculate sample mean and sample standard deviation along x and y."""
    if len(samples) == 0:
        return None
    mean = np.mean(samples, axis=0)
    std = np.std(samples, axis=0, ddof=1) if len(samples) > 1 else np.array([np.nan, np.nan])
    return {"n": len(samples), "mean": mean, "std": std}


def region_boxes_separate(stats_a, stats_b, sigmas=SEPARATION_SIGMAS):
    """True if mean +/- sigmas*std intervals do not overlap on x OR y."""
    if stats_a is None or stats_b is None:
        return False
    if stats_a["n"] < 2 or stats_b["n"] < 2:
        return False
    delta = np.abs(stats_a["mean"] - stats_b["mean"])
    threshold = sigmas * (stats_a["std"] + stats_b["std"])
    return bool(np.any(delta > threshold))


def validate_calibration(results):
    """Prototype separation check, NOT a measured classification accuracy.

    For each eye, every pair among center/left/right must have nonoverlapping
    +/- 1 SD ranges on at least one axis. This is a heuristic, not proof of
    90% accuracy or a substitute for held-out trials.
    """
    pairs = [("center", "left"), ("center", "right"), ("left", "right")]
    for eye in ("left", "right"):
        for a, b in pairs:
            if not region_boxes_separate(summarize(results[a][eye]),
                                         summarize(results[b][eye])):
                print(f"Not separated: {eye} pupil, {a} vs {b}")
                return False
    return True


def export_samples(results, attempt):
    """Save each recorded point with gaze region, eye, and sample index."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"calibration_samples_attempt_{attempt}.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gaze_direction", "eye", "sample_index", "pupil_x", "pupil_y"])
        for region, eye_data in results.items():
            for eye, samples in eye_data.items():
                for i, (x, y) in enumerate(samples):
                    writer.writerow([region, eye, i, x, y])
    print(f"Raw samples saved to: {output}")


def plot_calibration(results, attempt, passed):
    """Scatter all pupil coordinates, mean as X and +/- 1 SD as error bars."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, eye in zip(axes, ("left", "right")):
        for region in ("center", "right", "left"):
            samples = results[region][eye]
            color = COLORS[region]
            if len(samples) == 0:
                continue
            stats = summarize(samples)
            ax.scatter(samples[:, 0], samples[:, 1], s=12, alpha=0.25,
                       color=color, label=f"{region.capitalize()} samples (n={stats['n']})")
            # Averages plotted as X. Horizontal/vertical whiskers show
            # +/- one standard deviation in x/y, respectively.
            ax.errorbar(stats["mean"][0], stats["mean"][1],
                        xerr=stats["std"][0] if stats["n"] > 1 else None,
                        yerr=stats["std"][1] if stats["n"] > 1 else None,
                        fmt="x", markersize=12, markeredgewidth=2.5,
                        color=color, capsize=5, elinewidth=2,
                        label=f"{region.capitalize()} mean +/- 1 SD")
        ax.set_title(f"{eye.capitalize()} pupil")
        ax.set_xlabel("Pupil x coordinate (library pixels)")
        ax.set_ylabel("Pupil y coordinate (library pixels)")
        ax.grid(True, alpha=0.25)
        ax.set_aspect("equal", adjustable="datalim")
        ax.invert_yaxis()  # In image coordinates, positive y points downward.
        ax.legend(fontsize=7, loc="best")
    outcome = "PASS (heuristic)" if passed else "RECALIBRATION NEEDED"
    fig.suptitle(f"Eye-tracking calibration: attempt {attempt} - {outcome}\n"
                 "Dots: every valid 3-second sample | X: mean | Bars: +/- 1 SD on each axis",
                 fontsize=12)
    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    file_path = OUTPUT_DIR / f"calibration_plot_attempt_{attempt}.png"
    fig.savefig(file_path, dpi=180)
    print(f"Graph saved to: {file_path}")
    plt.show()  # Close the plot to continue/recalibrate.
    plt.close(fig)


def print_statistics(results):
    print("\nThree-second recording statistics (raw pupil coordinates):")
    for region in ("center", "right", "left"):
        for eye in ("left", "right"):
            stats = summarize(results[region][eye])
            if stats is None:
                print(f"  {region:6s} {eye:5s}: no valid samples")
            else:
                mx, my = stats["mean"]
                sx, sy = stats["std"]
                print(f"  {region:6s} {eye:5s}: n={stats['n']:3d}  "
                      f"mean=({mx:.2f}, {my:.2f})  "
                      f"std=({sx:.2f}, {sy:.2f})")


def main():
    gaze = GazeTracking()
    camera = Picamera2()
    camera.configure(camera.create_video_configuration(
        main={"size": (640, 480), "format": "RGB888"}))
    try:
        camera.start()
        attempt = 0
        while True:
            attempt += 1
            preview(camera, "Eye tracking calibration",
                    "Calibration will begin shortly...",
                    PREPARATION_SECONDS, "Prepare to look at three locations | ESC to exit")

            results = {}
            for region in ("center", "right", "left"):
                results[region] = record_position(region, gaze, camera)

            passed = validate_calibration(results)
            print_statistics(results)
            export_samples(results, attempt)
            print("Calibration successful." if passed else "Calibration failed; repeating calibration.")
            plot_calibration(results, attempt, passed)
            if passed:
                preview(camera, "Eye tracking calibration",
                        "Calibration complete!", 2.0,
                        "Results saved in calibration_results")
                break
    except CalibrationAborted:
        print("Calibration cancelled (ESC pressed).")
    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
