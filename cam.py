import cv2
import imutils
import time
import datetime
import os
# ---------- CONFIG ----------
CAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MIN_AREA = 1000
SNAPSHOT_DIR = "snapshots_cv"
ADAPT_ALPHA = 0.02   # running average weight for background adaptation
# ----------------------------
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
def tfn(prefix, ext):
    return f"{prefix}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext}"
cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
time.sleep(2.0)
bg = None
try:
    print("[INFO] Starting CV-only motion detection. Press q to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        small = imutils.resize(frame, width=500)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21,21), 0)
        if bg is None:
            bg = gray.copy().astype("float")
            continue
        # running average background
        cv2.accumulateWeighted(gray, bg, ADAPT_ALPHA)
        frameDelta = cv2.absdiff(gray, cv2.convertScaleAbs(bg))
        thresh = cv2.threshold(frameDelta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        cnts, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        motion_detected = False
        for c in cnts:
            if cv2.contourArea(c) < MIN_AREA:
                continue
            (x, y, w, h) = cv2.boundingRect(c)
            cv2.rectangle(small, (x, y), (x+w, y+h), (0, 255, 0), 2)
            motion_detected = True
        if motion_detected:
            fname = tfn(os.path.join(SNAPSHOT_DIR, "snap"), "jpg")
            cv2.imwrite(fname, frame)
            print(f"[EVENT] Motion detected — snapshot saved: {fname}")
        cv2.imshow("Frame", small)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
except KeyboardInterrupt:
    pass
finally:
    cap.release()
    cv2.destroyAllWindows()
