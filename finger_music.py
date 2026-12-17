import os, time
import cv2
import numpy as np
import pygame
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

folder = os.path.dirname(os.path.abspath(__file__))
model = os.path.join(folder, "hand_landmarker.task")

pygame.mixer.pre_init(44100, -16, 1)
pygame.mixer.init()

def make_tone(freq, dur=0.5):
    t = np.linspace(0, dur, int(44100 * dur), False)
    wave = np.sin(2 * np.pi * freq * t) * np.linspace(1, 0, len(t))
    data = (wave * 0.5 * 32767).astype(np.int16)
    if pygame.mixer.get_init()[2] == 2:        # stereo: copy to both ears
        data = np.column_stack((data, data))
    return pygame.sndarray.make_sound(data)

notes = [make_tone(f) for f in (261.63, 293.66, 329.63, 392.00)]  # C D E G
names = ["Index", "Middle", "Ring", "Pinky"]

tips = [8, 12, 16, 20]
joints = [6, 10, 14, 18]

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=model),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
was_up = [False] * 4

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)               # mirror view
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, int(time.time() * 1000))

    is_up = [False] * 4
    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        for i in range(4):
            # finger is up if its tip is higher on screen than its joint
            is_up[i] = lm[tips[i]].y < lm[joints[i]].y
            x, y = int(lm[tips[i]].x * w), int(lm[tips[i]].y * h)
            color = (0, 255, 0) if is_up[i] else (0, 0, 255)
            cv2.circle(frame, (x, y), 12, color, -1)
            
    for i in range(4):
        if is_up[i] and not was_up[i]:
            notes[i].play()
    was_up = is_up

    cv2.putText(frame, "Raise a finger to play. q = quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("Finger music", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()