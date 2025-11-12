import argparse
import cv2
import time
import threading
import collections
import os
import smtplib
from email.message import EmailMessage
from ultralytics import YOLO

# ---------- CONFIG ----------
SOURCE = 0  # 0 for webcam or "rtsp://..." for IP camera
FPS = 15
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Notification settings
COOLDOWN_SECONDS = 60           # per object class cooldown
MIN_CONFIDENCE = 0.4           # ignore detections under this confidence
SAVE_CLIP_SECONDS = 4          # how many seconds of buffer to save on event
CLIP_FPS = 15                  # fps for saved clip

# Email (SMTP) settings - use environment vars in production
SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USERNAME = os.environ.get("SMTP_USER", "dat16072001@gmail.com")   # replace or use env var
SMTP_PASSWORD = os.environ.get("SMTP_PASS", "joyb ncjc szoy zwka")      # use app password
EMAIL_FROM = SMTP_USERNAME
EMAIL_TO = os.environ.get("ALERT_TO", SMTP_USERNAME)  # recipient

# Where to store saved images/clips
OUT_DIR = "alerts"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- helper: email sender ----------
def send_email_with_attachment(subject: str, body: str, img_bytes: bytes, img_filename="snapshot.jpg", clip_path=None):
    """
    Send an email with one image attachment and optional video clip.
    Runs synchronously — call from a background thread to avoid blocking detection.
    """
    msg = EmailMessage()
    msg["From"] = EMAIL_FROM
    msg["To"] = EMAIL_TO
    msg["Subject"] = subject
    msg.set_content(body)

    # attach image
    msg.add_attachment(img_bytes, maintype="image", subtype="jpeg", filename=img_filename)

    # attach clip if provided
    if clip_path and os.path.exists(clip_path):
        with open(clip_path, "rb") as f:
            clip_data = f.read()
        # choose subtype 'mp4'
        msg.add_attachment(clip_data, maintype="video", subtype="mp4", filename=os.path.basename(clip_path))

    # send via SMTP (TLS)
    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(SMTP_USERNAME, SMTP_PASSWORD)
            smtp.send_message(msg)
        print(f"[email] Sent alert: {subject}")
    except Exception as e:
        print("[email] Failed to send:", e)


# ---------- main detection + buffering loop ----------
def run_detector_and_notify(source=SOURCE):
    # Load YOLO model (nano works best for CPU)
    model = YOLO("yolov8n.pt")  # change to your model or path
    # Optional: force specific device: model.device = "cpu" or "cuda:0"

    cap = cv2.VideoCapture(source if not isinstance(source, str) or not source.isdigit() else int(source))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # Circular buffer for last N frames
    max_buffer_frames = max(1, int(SAVE_CLIP_SECONDS * CLIP_FPS))
    frame_buffer = collections.deque(maxlen=max_buffer_frames)  # stores raw BGR frames

    # memory of last seen classes: class_name -> last_seen_timestamp
    last_seen = {}
    lock = threading.Lock()  # protect last_seen and buffer when accessed by threads

    def handle_new_object(class_name, frame, annotated_frame):
        """
        Called when a 'new' object class is detected.
        We save snapshot, a short clip, and send email in background thread.
        """
        now_ts = int(time.time())
        ts_str = time.strftime("%Y%m%d_%H%M%S", time.localtime(now_ts))
        img_name = f"{class_name}_{ts_str}.jpg"
        img_path = os.path.join(OUT_DIR, img_name)

        # Save snapshot (annotated)
        cv2.imwrite(img_path, annotated_frame)
        # Prepare image bytes for email attachment
        ret, jpg = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        img_bytes = jpg.tobytes()

        # Save a short clip using frames from buffer (if enough frames)
        clip_path = None
        with lock:
            buf_frames = list(frame_buffer)  # copy
        if buf_frames:
            out_clip = os.path.join(OUT_DIR, f"{class_name}_{ts_str}.mp4")
            h, w = buf_frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_clip, fourcc, CLIP_FPS, (w, h))
            for f in buf_frames:
                writer.write(f)
            writer.release()
            clip_path = out_clip

        # # Build email content
        # subject = f"Object detected: {class_name} @ {ts_str}"
        # body = f"A new object of class '{class_name}' was detected at {ts_str}.\n\nConfidence threshold: {MIN_CONFIDENCE}\n"

        # # Send email in background thread
        # t = threading.Thread(target=send_email_with_attachment, args=(subject, body, img_bytes, img_name, clip_path), daemon=True)
        # t.start()

    print("[detector] Starting loop...")
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[detector] Frame read failed; retrying in 0.5s")
            time.sleep(0.5)
            continue

        frame_count += 1
        # Optionally skip frames to reduce CPU
        # if frame_count % 1 != 0: continue

        # append raw frame to buffer
        with lock:
            frame_buffer.append(frame.copy())

        # Run YOLO inference
        results = model(frame, verbose=False)  # results is a list (len=1)
        r = results[0]
        boxes = r.boxes  # Boxes object
        # r.boxes.xyxy, r.boxes.conf, r.boxes.cls
        # get names
        # model.names maps class integer to label
        detected_classes = []
        annotated = frame.copy()
        for box in boxes:
            conf = float(box.conf[0]) if hasattr(box.conf, "__len__") else float(box.conf)
            cls_id = int(box.cls[0]) if hasattr(box.cls, "__len__") else int(box.cls)
            if conf < MIN_CONFIDENCE:
                continue
            label = model.model.names[cls_id] if hasattr(model, "model") and hasattr(model.model, "names") else str(cls_id)
            detected_classes.append((label, conf))
            # draw bbox and label
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, f"{label} {conf:.2f}", (x1, max(y1 - 6, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        # For each detected class, check cooldown
        now = time.time()
        for label, conf in detected_classes:
            with lock:
                last = last_seen.get(label, 0)
            if now - last >= COOLDOWN_SECONDS:
                # it's a "new" sighting for this class
                with lock:
                    last_seen[label] = now
                print(f"[detector] New object detected: {label} (conf={conf:.2f}) -> sending notification")
                # call handler (snapshot + clip + email)
                handle_new_object(label, frame, annotated)
            else:
                # already seen recently -> ignore
                pass

        # small sleep to limit loop speed (or rely on model speed)
        time.sleep(0.01)

    # never reached
    cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(SOURCE))
    args = parser.parse_args()
    run_detector_and_notify(args.source)
