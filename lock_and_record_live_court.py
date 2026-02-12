import cv2
import numpy as np
import argparse
import time
import sys
import signal
import subprocess
from pathlib import Path
from threading import Thread, Lock, Event
from flask import Flask, Response
from datetime import datetime

# =========================================================
# CONFIG
# =========================================================
PORT = 5001      # change if busy
ROI_Y_START = 0.35
RECORD_INTERVAL = 900
EMA_ALPHA = 0.25

# =========================================================
# GLOBALS
# =========================================================
app = Flask(__name__)
current_frame = None
frame_lock = Lock()
shutdown_event = Event()

manual_lock = False
manual_unlock = False
ema_corners = None

recording = False
raw_proc = None
cmp_proc = None
last_rotation = 0

# =========================================================
# CAMERA
# =========================================================
def get_camera(video_path=None):

    if video_path:
        print("🎬 Using recorded video")
        return cv2.VideoCapture(video_path)

    gst = (
        "nvarguscamerasrc ! "
        "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
        "nvvidconv flip-method=2 ! "
        "video/x-raw, format=BGRx ! videoconvert ! "
        "video/x-raw, format=BGR ! appsink drop=true sync=false"
    )
    print("📷 Using CSI camera")
    return cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)

# =========================================================
# RECORDING
# =========================================================
def start_recording(w, h, fps=30):

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path("recordings").mkdir(exist_ok=True)

    raw = subprocess.Popen(
        ["ffmpeg","-y","-f","rawvideo","-pix_fmt","bgr24",
         "-s",f"{w}x{h}","-r",str(fps),"-i","-",
         "-c:v","libx264","-preset","ultrafast",
         f"recordings/raw_{ts}.mp4"],
        stdin=subprocess.PIPE
    )

    cmp = subprocess.Popen(
        ["ffmpeg","-y","-f","rawvideo","-pix_fmt","bgr24",
         "-s",f"{w}x{h}","-r",str(fps),"-i","-",
         "-c:v","libx264","-crf","32","-preset","slow",
         f"recordings/compact_{ts}.mp4"],
        stdin=subprocess.PIPE
    )

    print("🎥 Recording started")
    return raw, cmp

# =========================================================
# PIPELINE (simplified but same logic)
# =========================================================
def pipeline(video_path):

    global current_frame, manual_lock, manual_unlock
    global ema_corners, recording, raw_proc, cmp_proc, last_rotation

    cap = get_camera(video_path)

    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Cannot read source")

    h, w = frame.shape[:2]

    world = np.array([
        [0,0],
        [6.10,0],
        [6.10,6.10],
        [0,6.10]
    ], np.float32)

    H_locked = None
    locked = False

    while not shutdown_event.is_set():

        ret, frame = cap.read()
        if not ret:
            continue

        vis = frame.copy()

        # ---- Preview auto court (replace with your detection later) ----
        if ema_corners is None:
            ema_corners = np.array([
                [200,500],[1000,500],[900,200],[300,200]
            ],np.float32)

        cv2.polylines(vis,[ema_corners.astype(int)],True,(0,255,255),2)

        if manual_lock:
            H,_ = cv2.findHomography(world, ema_corners)
            if H is not None:
                H_locked = H
                locked = True
                raw_proc, cmp_proc = start_recording(w,h)
                recording = True
                last_rotation = time.time()
                print("🔒 LOCKED")
            manual_lock = False

        if locked:
            court = cv2.perspectiveTransform(
                world.reshape(-1,1,2), H_locked
            ).astype(int)

            cv2.polylines(vis,[court.reshape(-1,2)],True,(0,255,0),3)

            if recording:
                raw_proc.stdin.write(vis.tobytes())
                cmp_proc.stdin.write(vis.tobytes())

        if manual_unlock:
            locked=False
            ema_corners=None
            manual_unlock=False
            recording=False
            print("🔓 UNLOCKED")

        cv2.putText(vis,
            "LOCKED" if locked else "UNLOCKED",
            (30,40),
            cv2.FONT_HERSHEY_SIMPLEX,1.2,
            (0,255,0) if locked else (0,255,255),3)

        with frame_lock:
            current_frame = vis

    cap.release()

# =========================================================
# FLASK STREAM
# =========================================================
def gen_frames():
    while not shutdown_event.is_set():
        with frame_lock:
            if current_frame is None:
                time.sleep(0.03)
                continue
            _, buf = cv2.imencode(".jpg", current_frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buf.tobytes() + b"\r\n")

@app.route("/")
def index():
    return """
    <html><body style="margin:0;background:black">
    <div style="position:fixed;top:10px;right:10px">
    <form action="/lock" method="post"><button>LOCK</button></form>
    <form action="/unlock" method="post"><button>UNLOCK</button></form>
    </div>
    <img src="/video_feed" style="width:100%">
    </body></html>
    """

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/lock", methods=["POST"])
def lock():
    global manual_lock
    manual_lock = True
    return ("",204)

@app.route("/unlock", methods=["POST"])
def unlock():
    global manual_unlock
    manual_unlock = True
    return ("",204)

# =========================================================
# MAIN
# =========================================================
def shutdown(sig, frame):
    shutdown_event.set()
    sys.exit(0)

signal.signal(signal.SIGINT, shutdown)
signal.signal(signal.SIGTERM, shutdown)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--video")
    args = parser.parse_args()

    Thread(target=pipeline,args=(args.video,),daemon=True).start()

    print(f"🌐 Running on port {PORT}")
    app.run(host="0.0.0.0", port=PORT, threaded=True)

