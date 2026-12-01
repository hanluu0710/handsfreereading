"""
Demonstration of the GazeTracking library.
Check the README.md for complete documentation.
"""

import sys

import cv2
from picamera2 import Picamera2

from gaze_tracking import GazeTracking

gaze = GazeTracking()
picam2 = Picamera2()
config = picam2.create_video_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()

#webcam = cv2.VideoCapture(0)

#if not webcam.isOpened():
    #sys.exit("Could not open the webcam. Check that it is connected and that camera permissions are granted.")

while True:
    # We get a new frame from the webcam
    #ret, frame = webcam.read()
    frame = picam2.capture_array()
    #if not ret or frame is None:
    if frame is None:
        sys.exit("Lost the webcam stream. Check that no other app is using the camera.")

    # We send this frame to GazeTracking to analyze it
    gaze.refresh(frame)

    frame = gaze.annotated_frame()
    text = ""

    if gaze.is_blinking():
        text = "Blinking"
    elif gaze.is_right():
        text = "Looking right"
    elif gaze.is_left():
        text = "Looking left"
    elif gaze.is_center():
        text = "Looking center"

    cv2.putText(frame, text, (90, 60), cv2.FONT_HERSHEY_DUPLEX, 1.6, (147, 58, 31), 2)

    left_pupil = gaze.pupil_left_coords()
    right_pupil = gaze.pupil_right_coords()
    cv2.putText(frame, f"Left pupil:  {left_pupil}", (90, 130), cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 1)
    cv2.putText(frame, f"Right pupil: {right_pupil}", (90, 165), cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 1)

    cv2.imshow("Demo", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

#webcam.release()
picam2.stop()
cv2.destroyAllWindows()
