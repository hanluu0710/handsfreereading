"""Standalone page-turn gaze demo; no motor commands are transmitted.
Run next to calibration_normalized_2.py after successful calibration.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from picamera2 import Picamera2
from gaze_tracking import GazeTracking
from calibration_normalized_2 import (
    normalize_pupil, calculate_statistics, validate_calibration,
    DIRECTIONS, EYES, RESULTS, GAZE_TINTS, TINT_ALPHA,
)

WINDOW = 'Eye tracking - page turn demo'
DWELL_SECONDS = 5.0
UNKNOWN_TOLERANCE = 0.30  # brief blink/dropout; does not count toward dwell
MAX_FRAME_GAP = 0.60      # reset if frames arrive too slowly
NEUTRAL_SECONDS = 0.50   # continuous neutral gaze to arm/rearm
MESSAGE_SECONDS = 2.0    # simulated page turn / feedback duration
MATCH_STD = 3.0          # runtime acceptance box, not calibration validation
MIN_HALF_WIDTH = 0.04    # normalized units; prevents overly narrow boxes
MESSAGES = {'right': 'Turn page forward', 'left': 'Turn page backward'}


def load_calibration(attempt=None):
    """Load and revalidate a saved CSV; default to newest passing attempt."""
    candidates = []
    for path in RESULTS.glob('normalized_samples_attempt_*.csv'):
        suffix = path.stem.rsplit('_', 1)[-1]
        if suffix.isdecimal() and (attempt is None or int(suffix) == attempt):
            candidates.append((int(suffix), path))
    for number, path in sorted(candidates, reverse=True):
        recordings = {region: [] for region in DIRECTIONS}
        try:
            with path.open(newline='') as file:
                for row in csv.DictReader(file):
                    values = tuple(float(row[key]) for key in (
                        'time_s', 'left_raw_x', 'left_raw_y', 'right_raw_x',
                        'right_raw_y', 'left_norm_x', 'left_norm_y',
                        'right_norm_x', 'right_norm_y'))
                    if not np.isfinite(values).all() or not all(0 <= v <= 1 for v in values[5:]):
                        raise ValueError('Invalid coordinates in CSV')
                    recordings[row['region']].append(values)
            stats = calculate_statistics(recordings)
            if validate_calibration(recordings, stats):
                print(f'Using calibration attempt {number}: {path}')
                return stats
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
            print(f'Skipping {path.name}: {exc}')
    raise RuntimeError('No valid saved calibration found. Run calibration_normalized_2.py first.')


def read_pupils(gaze, frame):
    """Return both normalized pupil coordinates, or None if tracking is invalid."""
    gaze.refresh(frame)
    if gaze.is_blinking():
        return None
    left = normalize_pupil(gaze.eye_left, gaze.pupil_left_coords())
    right = normalize_pupil(gaze.eye_right, gaze.pupil_right_coords())
    if left is None or right is None:
        return None
    return {'left': np.asarray(left), 'right': np.asarray(right)}


def classify_gaze(pupils, stats):
    """Both eyes must independently match exactly one common gaze region."""
    if pupils is None:
        return 'unknown'
    matches = []
    for eye in EYES:
        eye_matches = []
        for region in DIRECTIONS:
            mean, std = stats[region][eye]
            half_width = np.maximum(MATCH_STD * std, MIN_HALF_WIDTH)
            if np.all(np.abs(pupils[eye] - mean) <= half_width):
                eye_matches.append(region)
        if len(eye_matches) != 1:
            return 'unknown'
        matches.append(eye_matches[0])
    return matches[0] if matches[0] == matches[1] else 'unknown'


class PageTurnState:
    """Dwell, simulated motor completion, and neutral rearming state machine."""
    def __init__(self):
        self.state = 'WAIT_NEUTRAL'
        self.direction = None
        self.dwell = 0.0
        self.neutral_since = None
        self.unknown_since = None
        self.last_time = None
        self.last_region = None
        self.confirm_until = 0.0
        self.count = 0

    def reset_dwell(self):
        self.direction = None
        self.dwell = 0.0
        self.unknown_since = None

    def update(self, region, now):
        """Return (message, display tint region); emit one event per confirmation."""
        dt = 0.0 if self.last_time is None else now - self.last_time
        previous = self.last_region
        self.last_time, self.last_region = now, region
        if dt > MAX_FRAME_GAP:
            self.reset_dwell()
            self.neutral_since = None
            previous = None
            dt = 0.0

        if self.state == 'CONFIRMED':
            if now < self.confirm_until:
                return MESSAGES[self.direction], self.direction
            self.state = 'WAIT_NEUTRAL'
            self.neutral_since = None
            self.reset_dwell()

        if self.state == 'WAIT_NEUTRAL':
            if region == 'center':
                if self.neutral_since is None:
                    self.neutral_since = now
                if now - self.neutral_since >= NEUTRAL_SECONDS:
                    self.state = 'ARMED'
                    return 'Ready - look left or right', 'center'
            else:
                self.neutral_since = None
            return 'Look at center to arm', region

        if region == 'center':
            self.reset_dwell()
            return 'Neutral - no action', 'center'
        if region == 'unknown':
            if self.direction is not None:
                if self.unknown_since is None:
                    self.unknown_since = now
                if now - self.unknown_since > UNKNOWN_TOLERANCE:
                    self.reset_dwell()
            return 'Tracking uncertain - no action', 'unknown'

        # A new direction, or a long tracking dropout, starts a new dwell.
        if (region != self.direction or
            (self.unknown_since is not None and
             now - self.unknown_since > UNKNOWN_TOLERANCE)):
            self.reset_dwell()
            self.direction = region
        elif previous == region:
            self.dwell += dt
        self.unknown_since = None
        if self.dwell >= DWELL_SECONDS:
            self.state = 'CONFIRMED'
            self.confirm_until = now + MESSAGE_SECONDS
            self.count += 1
            print(f'Request {self.count}: {MESSAGES[region]}', flush=True)
            return MESSAGES[region], region
        return f'Hold {region}: {self.dwell:.1f}/{DWELL_SECONDS:g} s', region


def display_frame(frame, message, region, controller):
    """Apply tint only after pupil detection; ESC exits."""
    image = frame.copy()
    if region in GAZE_TINTS:
        overlay = np.full_like(image, GAZE_TINTS[region])
        alpha = 0.70 if controller.state == 'CONFIRMED' else TINT_ALPHA
        image = cv2.addWeighted(image, 1-alpha, overlay, alpha, 0)
    else:
        image = cv2.addWeighted(image, 0.65, np.full_like(image, 100), 0.35, 0)
    lines = [message, f'State: {controller.state} | Requests: {controller.count} | ESC: quit']
    for i, text in enumerate(lines):
        position = (12, 35 + 30*i)
        scale = 0.8 if i == 0 else 0.48
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), 4, cv2.LINE_AA)
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), 2, cv2.LINE_AA)
    if controller.state == 'ARMED' and controller.direction and region == controller.direction:
        width = int((image.shape[1]-24) * min(1, controller.dwell/DWELL_SECONDS))
        cv2.rectangle(image, (12, 80), (image.shape[1]-12, 95), (0,0,0), 2)
        if width:
            cv2.rectangle(image, (12,80), (12+width,95), (255,255,255), -1)
    cv2.imshow(WINDOW, image)
    return (cv2.waitKey(1) & 0xff) != 27


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, help='Use a particular saved calibration attempt')
    args = parser.parse_args()
    try:
        stats = load_calibration(args.attempt)
    except RuntimeError as exc:
        print(exc)
        return
    gaze = GazeTracking()
    controller = PageTurnState()
    camera = Picamera2()
    try:
        camera.configure(camera.create_video_configuration(
            main={'size': (640,480), 'format': 'RGB888'}))
        camera.start()
        while True:
            frame = camera.capture_array()
            pupils = read_pupils(gaze, frame)
            region = classify_gaze(pupils, stats)
            message, tint = controller.update(region, time.monotonic())
            if not display_frame(gaze.annotated_frame(), message, tint, controller):
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
