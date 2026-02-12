import cv2
import time
import numpy as np
from flask import Flask, Response
from threading import Thread, Lock
from pathlib import Path

from shared import gate

VIDEO_PATH = "/home/unvision/project/recordings/pickleball_court.mp4"

app = Flask(__name__)
current_frame = None
frame_lock = Lock()

SHARED = Path("shared")
SHARED.mkdir(exist_ok=True)
LOCKED_PATH = SHARED / "locked_court_geometry.npy"

COURT_WIDTH = 6.10
COURT_HALF_LENGTH = 6.70
NVZ_DISTANCE = 2.13


def fit_line(points):
    pts = np.array(points, np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
    return float(vx), float(vy), float(x0), float(y0)


def intersect(l1, l2):
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]], np.float32)
    B = np.array([x2 - x1, y2 - y1], np.float32)
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = float(np.linalg.solve(A, B)[0])
    return int(x1 + t * vx1), int(y1 + t * vy1)


def pipeline_loop():
    global current_frame

    cap = cv2.VideoCapture(VIDEO_PATH, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError("❌ Cannot open video")

    print("🎬 Streaming MP4 over HTTP")

    locked_geometry = None

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        h, w = frame.shape[:2]
        roi = frame[int(0.35 * h):, :]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 160)

        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, 120,
            minLineLength=100, maxLineGap=20
        )

        if lines is not None and locked_geometry is None:
            horiz, oblique = [], []
            for l in lines[:, 0]:
                x1, y1, x2, y2 = l
                if abs(y1 - y2) < 15:
                    horiz.append(l)
                else:
                    oblique.append(l)

            if len(horiz) >= 2 and len(oblique) >= 2:
                baseline_seg = max(horiz, key=lambda l: (l[1] + l[3]) / 2)
                left_seg = min(oblique, key=lambda l: min(l[0], l[2]))
                right_seg = max(oblique, key=lambda l: max(l[0], l[2]))

                baseline = fit_line([(baseline_seg[0], baseline_seg[1]),
                                     (baseline_seg[2], baseline_seg[3])])
                left = fit_line([(left_seg[0], left_seg[1]),
                                 (left_seg[2], left_seg[3])])
                right = fit_line([(right_seg[0], right_seg[1]),
                                  (right_seg[2], right_seg[3])])

                vx, vy, x0, y0 = baseline
                top = (vx, vy, x0, y0 - NVZ_DISTANCE * 40)

                BL = intersect(left, baseline)
                BR = intersect(right, baseline)
                TL = intersect(left, top)
                TR = intersect(right, top)

                if None not in (BL, BR, TL, TR):
                    image_pts = np.array([BL, BR, TR, TL], np.float32)
                    if gate.is_valid_court(image_pts, roi.shape):
                        locked_geometry = image_pts.astype(int)
                        np.save(LOCKED_PATH, locked_geometry)
                        print("✅ Court locked")

        if locked_geometry is not None:
            cv2.polylines(roi, [locked_geometry], True, (0, 0, 255), 3)

        with frame_lock:
            current_frame = roi.copy()


def gen_frames():
    while True:
        with frame_lock:
            if current_frame is None:
                time.sleep(0.01)
                continue
            frame = current_frame.copy()

        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")


@app.route("/")
def index():
    return """
    <html>
      <body style="background:black;text-align:center;">
        <h3 style="color:white;">MP4 Court Stream Test</h3>
        <img src="/video_feed">
      </body>
    </html>
    """


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    Thread(target=pipeline_loop, daemon=True).start()
    print("📡 http://<JETSON-IP>:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)

