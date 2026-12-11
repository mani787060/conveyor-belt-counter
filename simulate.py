"""Synthetic off-angle belt video with known ground truth, used to test the counter."""
import json
import sys
import cv2
import numpy as np

rng = np.random.default_rng(3)
PX, L, Wd, FPS, SECS = 8, 80, 30, 30, 30
W, H = L * PX, Wd * PX


def speed(t):  # cm/s: normal, slow, stopped, normal
    return 12 if t < 10 else 6 if t < 16 else 0 if t < 20 else 12


# long strip of belt texture with irregular speckles
strip = np.full((H, 4000, 3), 70, np.uint8)
for _ in range(2500):
    c = (int(rng.integers(0, 4000)), int(rng.integers(0, H)))
    cv2.circle(strip, c, int(rng.integers(1, 4)), [int(rng.integers(110, 160))] * 3, -1)

# objects: (start x in cm, y in cm, shape, size). Includes touching pairs.
colors = [(40, 60, 200), (200, 120, 30), (40, 180, 60), (30, 200, 230)]
xs = [-8, -22, -28, -50, -66, -71.1, -95, -118, -140, -146, -175, -200]
FLUSH = "--flush" in sys.argv  # worst case: boxes already face-to-face on entry
objs = []
for i, x in enumerate(xs):
    shape = "circle" if i in (4, 5) else "box"
    y = 15 if i in (4, 5) else float(rng.uniform(8, 22))
    if i in (1, 8):
        y = 13.0
    if i in (2, 9):
        y = 13.0 if FLUSH else 17.5  # corner/partial contact
    objs.append((x, y, shape, 3 if shape == "box" else 2.6, colors[i % 4]))

src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
dst = np.float32([[110, 120], [560, 90], [610, 390], [50, 360]])
M = cv2.getPerspectiveTransform(src, dst)
vw = cv2.VideoWriter("sim.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
travel, passed = 0.0, set()
for f in range(SECS * FPS):
    t = f / FPS
    T = np.float32([[1, 0, travel * PX], [0, 1, 0]])
    top = cv2.warpAffine(strip, T, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    for i, (x0, y, shape, s, col) in enumerate(objs):
        x = x0 + travel
        if x >= 0.65 * L:
            passed.add(i)
        c = (int(x * PX), int(y * PX))
        if shape == "circle":
            cv2.circle(top, c, int(s * PX), col, -1, cv2.LINE_AA)
        else:
            h = int(s * PX)
            cv2.rectangle(top, (c[0] - h, c[1] - h), (c[0] + h, c[1] + h), col, -1)
    img = np.full((480, 640, 3), (150, 160, 165), np.uint8)
    cv2.warpPerspective(top, M, (640, 480), img, borderMode=cv2.BORDER_TRANSPARENT)
    gain = 1.0 if t < 13 else 0.7 if t < 23 else 1.15  # sudden lighting changes
    img = np.clip(img * gain + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    vw.write(img)
    travel += speed(t) / FPS
vw.release()
json.dump({"points": dst.tolist(), "length_cm": L, "width_cm": Wd}, open("sim_calib.json", "w"))
print("true count:", len(passed))
