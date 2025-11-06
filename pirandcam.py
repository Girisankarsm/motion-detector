import cv2
import imutils
import time
import datetime
import os
import RPi.GPIO as GPIO

# ---------- CONFIG ----------
PIR_PIN = 17            # BCM numbering
CAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MIN_AREA = 800         # min contour area to consider motion (tune this)
POST_RECORD_SECONDS = 6  # seconds to record after motion confirmed
SNAPSHOT_DIR = "snapshots"
VIDEO_DIR = "clips"
DEBOUNCE_SECONDS = 3    # time to ignore repeated triggers
PIR_WARMUP = 30         # seconds PIR warmup
# ----------------------------
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)
# Setup GPIO
GPIO.setmode(GPIO.BCM)
GPIO.setup(PIR_PIN, GPIO.IN)
def timestamped_filename(prefix, ext):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}.{ext}"
def save_snapshot(frame):
    fname = timestamped_filename(os.path.join(SNAPSHOT_DIR, "snap"), "jpg")
    cv2.imwrite(fname, frame)
    print(f"[INFO] Snapshot saved: {fname}")
def record_clip(frames, fps=20.0):
    """frames: list of frames (BGR). Save as mp4 using OpenCV."""
    if not frames:
        return
    fname = timestamped_filename(os.path.join(VIDEO_DIR, "clip"), "mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(fname, fourcc, fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()
    print(f"[INFO] Video clip saved: {fname}")
print("[INFO] Initializing camera...")
cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
time.sleep(2.0)  # camera warm-up
print(f"[INFO] PIR warm-up for {PIR_WARMUP} seconds...")
time.sleep(PIR_WARMUP)
last_trigger_time = 0
try:
    # Optionally capture a background frame (median or first frame)
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Could not read from camera.")
    first_gray = cv2.cvtColor(imutils.resize(frame, width=500), cv2.COLOR_BGR2GRAY)
    first_gray = cv2.GaussianBlur(first_gray, (21, 21), 0)
    print("[INFO] Monitoring for motion (press CTRL+C to stop)")
    while True:
        pir_state = GPIO.input(PIR_PIN)
        if pir_state:
            now = time.time()
            if now - last_trigger_time < DEBOUNCE_SECONDS:
                # ignore bounces/very recent triggers
                time.sleep(0.1)
                continue
            print("[INFO] PIR triggered. Capturing frames for verification...")
            last_trigger_time = now
            # collect frames for a short period to verify motion and save clip
            frames_buffer = []
            motion_confirmed = False
            start = time.time()
            while time.time() - start < 3.0:  # capture 3 seconds for verification
                ret, frame = cap.read()
                if not ret:
                    break
                frames_buffer.append(frame.copy())
                small = imutils.resize(frame, width=500)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (21,21), 0)
                # compute difference vs first_gray
                frameDelta = cv2.absdiff(first_gray, gray)
                thresh = cv2.threshold(frameDelta, 25, 255, cv2.THRESH_BINARY)[1]
                thresh = cv2.dilate(thresh, None, iterations=2)
                cnts, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts:
                    if cv2.contourArea(c) < MIN_AREA:
                        continue
                    motion_confirmed = True
                    break
                if motion_confirmed:
                    break
            if motion_confirmed:
                print("[ALERT] Motion confirmed by CV.")
                # Save snapshot
                save_snapshot(frames_buffer[-1])
                # Keep recording for POST_RECORD_SECONDS seconds
                end_time = time.time() + POST_RECORD_SECONDS
                post_frames = frames_buffer[:]  # start with the buffer
                while time.time() < end_time:
                    ret, f = cap.read()
                    if not ret:
                        break
                    post_frames.append(f.copy())
                # Save clip
                record_clip(post_frames, fps=20.0)
                # update background frame to current (optional: use running average instead)
                first_gray = cv2.cvtColor(imutils.resize(post_frames[-1], width=500), cv2.COLOR_BGR2GRAY)
                first_gray = cv2.GaussianBlur(first_gray, (21,21), 0)
            else:
                print("[INFO] PIR trigger but no CV-confirmed motion. Ignoring.")
        else:
            # idle: small sleep to reduce CPU usage
            time.sleep(0.1)
except KeyboardInterrupt:
    print("\n[INFO] Exiting and cleaning up.")
finally:
    cap.release()
    GPIO.cleanup()
