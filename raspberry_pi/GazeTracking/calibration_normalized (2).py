"""Standalone three-direction calibration demo for Picamera2 and GazeTracking."""
import csv
import time
from pathlib import Path
from itertools import combinations

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Save plots without mixing GTK/Qt GUI backends.
import matplotlib.pyplot as plt
from picamera2 import Picamera2
from gaze_tracking import GazeTracking

DIRECTIONS = ('center', 'right', 'left')
EYES = ('left', 'right')
MIN_SAMPLES = 5  # provisional demo threshold
STD_MULTIPLIER = 1.0
RESULTS = Path(__file__).resolve().parent / 'calibration_results'
WINDOW = 'Eye tracking calibration'
TIMEOUT = 180
# OpenCV display colors use BGR order. Match the plot's gaze colors.
GAZE_TINTS = {'center': (255, 90, 0), 'right': (0, 125, 255),
              'left': (0, 220, 0)}
TINT_ALPHA = 0.45  # 0 = original frame, 1 = solid color
PLOT_WINDOW = 'Calibration results'
TARGETS = {'center': 'center of the book', 'right': 'upper-right of book',
           'left': 'upper-left of book'}


def normalize_pupil(eye, pupil):
    """Normalize full-frame pupil coordinates using the six eye landmarks."""
    if eye is None or pupil is None:
        return None
    landmarks = getattr(eye, 'landmark_points', None)
    if landmarks is None:
        raise RuntimeError('GazeTracking Eye.landmark_points is unavailable; check library version.')
    points = np.asarray(landmarks, dtype=float)
    if points.shape != (6, 2) or not np.isfinite(points).all():
        return None
    minimum = points.min(axis=0)
    size = points.max(axis=0) - minimum
    if np.any(size <= 0):
        return None
    normalized = (np.asarray(pupil, dtype=float) - minimum) / size
    # Reject impossible positions instead of clipping them to the boundary.
    if not np.isfinite(normalized).all() or np.any(normalized < 0) or np.any(normalized > 1):
        return None
    return tuple(normalized)


def display_instruction(frame, text, region=None):
    # Tint a display-only copy; never alter the frame used for pupil detection.
    frame = frame.copy()
    if region in GAZE_TINTS:
        overlay = np.full_like(frame, GAZE_TINTS[region])
        frame = cv2.addWeighted(frame, 1 - TINT_ALPHA, overlay, TINT_ALPHA, 0)
    # Dark outline keeps the white instruction readable over any tint.
    cv2.putText(frame, text, (12, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (12, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow(WINDOW, frame)
    if cv2.waitKey(1) & 0xFF == 27:
        raise KeyboardInterrupt


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('Calibration exceeded 180 seconds.')


def instruction_period(camera, text, duration, deadline, region=None):
    end = time.monotonic() + duration
    while time.monotonic() < end:
        check_deadline(deadline)
        display_instruction(camera.capture_array(), text, region)


def record_position(region, gaze, camera, deadline):
    instruction_period(camera, f'Look toward {TARGETS[region]}', 2, deadline, region)
    rows = []
    processed = 0
    start = time.monotonic()
    while time.monotonic() - start < 3:
        check_deadline(deadline)
        frame = camera.capture_array()
        timestamp = time.monotonic() - start
        if timestamp >= 3:
            break
        gaze.refresh(frame)
        processed += 1
        text = f'Keep looking {region}: {len(rows)} valid'
        if not gaze.is_blinking():
            raw_left = gaze.pupil_left_coords()
            raw_right = gaze.pupil_right_coords()
            left = normalize_pupil(gaze.eye_left, raw_left)
            right = normalize_pupil(gaze.eye_right, raw_right)
            if left is not None and right is not None:
                rows.append((timestamp, *raw_left, *raw_right, *left, *right))
            else:
                text = 'Tracking unavailable - keep looking ' + region
        else:
            text = 'Blinking'
        display_instruction(gaze.annotated_frame(), text, region)
    print(f'{region}: {len(rows)}/{processed} valid paired frames')
    return rows


def eye_samples(rows, eye):
    start = 5 if eye == 'left' else 7
    return np.asarray(rows, dtype=float).reshape(-1, 9)[:, start:start+2]


def calculate_statistics(recordings):
    statistics = {}
    print('\nThree-second recording statistics (normalized pupil coordinates):')
    for region in DIRECTIONS:
        statistics[region] = {}
        for eye in EYES:
            samples = eye_samples(recordings[region], eye)
            if len(samples) == 0:
                print(f'{region:6} {eye:5}: n=0; no valid measurements')
                continue
            mean = np.mean(samples, axis=0)
            std = np.std(samples, axis=0, ddof=0)
            statistics[region][eye] = (mean, std)
            print(f'{region:6} {eye:5}: n={len(samples):3} '
                  f'mean=({mean[0]:.4f}, {mean[1]:.4f}) '
                  f'std=({std[0]:.4f}, {std[1]:.4f})')
    return statistics


def validate_calibration(recordings, statistics):
    if any(len(recordings[r]) < MIN_SAMPLES for r in DIRECTIONS):
        print(f'Insufficient data: need at least {MIN_SAMPLES} paired frames per region.')
        return False
    valid = True
    for eye in EYES:
        for a, b in combinations(DIRECTIONS, 2):
            ma, sa = statistics[a][eye]
            mb, sb = statistics[b][eye]
            # Axis-aligned mean +/- k*std rectangles are disjoint if at
            # least one coordinate interval is disjoint. Touching fails.
            if not np.any(np.abs(ma - mb) > STD_MULTIPLIER * (sa + sb)):
                print(f'Not separated: {eye} pupil, {a} vs {b}')
                valid = False
    return valid


def next_attempt_number():
    """Continue numbering from the highest existing PNG or CSV suffix."""
    highest = 0
    for pattern in ('normalized_plot_attempt_*.png',
                    'normalized_samples_attempt_*.csv'):
        for path in RESULTS.glob(pattern):
            suffix = path.stem.rsplit('_', 1)[-1]
            if suffix.isdecimal():
                highest = max(highest, int(suffix))
    return highest + 1


def display_plot(plot_path):
    """Display the saved PNG using OpenCV, keeping Matplotlib on Agg."""
    image = cv2.imread(str(plot_path))
    if image is None:
        print(f'Could not open graph: {plot_path}')
        return
    cv2.namedWindow(PLOT_WINDOW, cv2.WINDOW_NORMAL)
    height, width = image.shape[:2]
    scale = min(1.0, 1100 / width, 650 / height)
    cv2.resizeWindow(PLOT_WINDOW, int(width * scale), int(height * scale))
    cv2.imshow(PLOT_WINDOW, image)
    print('Press any key in the plot window, or close it, to exit.')
    try:
        while True:
            if cv2.waitKey(100) >= 0:
                break
            try:
                if cv2.getWindowProperty(PLOT_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        cv2.destroyAllWindows()


def save_results(recordings, statistics, attempt, valid):
    RESULTS.mkdir(exist_ok=True)
    csv_path = RESULTS / f'normalized_samples_attempt_{attempt}.csv'
    with csv_path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['region', 'time_s', 'left_raw_x', 'left_raw_y',
                         'right_raw_x', 'right_raw_y', 'left_norm_x',
                         'left_norm_y', 'right_norm_x', 'right_norm_y'])
        for region in DIRECTIONS:
            writer.writerows((region, *row) for row in recordings[region])
    print(f'Samples saved to: {csv_path}')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    colors = {'center': 'tab:blue', 'right': 'tab:orange', 'left': 'tab:green'}
    for eye, ax in zip(EYES, axes):
        for region in DIRECTIONS:
            samples = eye_samples(recordings[region], eye)
            if not len(samples):
                continue
            color = colors[region]
            mean, std = statistics[region][eye]
            ax.scatter(samples[:, 0], samples[:, 1], color=color, alpha=.5,
                       label=f'{region} (n={len(samples)})')
            ax.errorbar(*mean, xerr=std[0]*STD_MULTIPLIER,
                        yerr=std[1]*STD_MULTIPLIER, fmt='X', color=color,
                        markersize=9, capsize=5, elinewidth=2)
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle(mean-STD_MULTIPLIER*std,
                                   *(2*STD_MULTIPLIER*std),
                                   facecolor=color, edgecolor=color, alpha=.12))
        ax.set(title=f'{eye.capitalize()} pupil', xlabel='Normalized x',
               ylabel='Normalized y')
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)  # match image coordinates: y increases downward
        ax.grid(alpha=.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.suptitle(f'Attempt {attempt}: {"PASS" if valid else "FAIL"} | '
                 f'X = mean; bars/rectangles = +/- {STD_MULTIPLIER:g} std')
    plot_path = RESULTS / f'normalized_plot_attempt_{attempt}.png'
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f'Graph saved to: {plot_path}')
    return plot_path


def main():
    gaze = GazeTracking()
    camera = Picamera2()
    successful_plot = None
    try:
        camera.configure(camera.create_video_configuration(
            main={'size': (640, 480), 'format': 'RGB888'}))
        camera.start()
        deadline = time.monotonic() + TIMEOUT
        attempt = next_attempt_number() - 1
        while True:
            check_deadline(deadline)
            attempt += 1
            print(f'\nCalibration attempt {attempt}')
            instruction_period(camera, 'Calibration beginning - prepare', 4, deadline)
            recordings = {r: record_position(r, gaze, camera, deadline)
                          for r in DIRECTIONS}
            statistics = calculate_statistics(recordings)
            valid = validate_calibration(recordings, statistics)
            plot_path = save_results(recordings, statistics, attempt, valid)
            check_deadline(deadline)
            if valid:
                print('Calibration complete.')
                successful_plot = plot_path
                break
            print('Calibration failed; repeating calibration.')
    except (KeyboardInterrupt, TimeoutError) as exc:
        print(str(exc) or 'Calibration cancelled.')
    finally:
        camera.close()
        cv2.destroyAllWindows()

    if successful_plot is not None:
        display_plot(successful_plot)


if __name__ == '__main__':
    main()
