import argparse
import cv2
import threading
import time
from flask import Flask, Response, request, abort, jsonify
from flask_httpauth import HTTPTokenAuth
import secrets
import os

from ultralytics import YOLO
import cv2

# email services
import smtplib
from email.message import EmailMessage



# Where to store saved images/clips
ALERT_DIR = "alerts"
os.makedirs(ALERT_DIR, exist_ok=True)

# Configuration
DEFAULT_FPS = 15
FRAME_WIDTH = None  # set to int (e.g., 640) to resize
FRAME_HEIGHT = None  # set to int (e.g., 480)

app = Flask(__name__)
auth = HTTPTokenAuth(scheme='Bearer')
model = YOLO('yolo11n.pt')
last_seen = {}  # class_name -> timestamp
COOLDOWN_SECONDS = 60
MIN_CONFIDENCE = 0.4

# In-memory token store (for demo). In production, use DB or environment var.
TOKENS = set()

# Camera reader thread (producer)
class CameraStreamer:
    def __init__(self, src=0, fps=DEFAULT_FPS):
        self.src = src
        self.fps = fps
        self.capture = None
        self.frame = None
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._reader, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _open(self):
        # Use FFMPEG backend for RTSP (if available)
        try:
            if isinstance(self.src, int):
                self.capture = cv2.VideoCapture(self.src)
            else:
                # Try with FFMPEG backend on systems that support it
                self.capture = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
        except Exception:
            self.capture = cv2.VideoCapture(self.src)

        if not self.capture.isOpened():
            print(f"[CameraStreamer] Failed to open source: {self.src}")
            return False
        # Optionally set capture properties
        if FRAME_WIDTH:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        if FRAME_HEIGHT:
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        return True

    def _reader(self):
        backoff = 1.0
        while not self.stopped.is_set():
            if self.capture is None or not self.capture.isOpened():
                ok = self._open()
                if not ok:
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 10)
                    continue
                backoff = 1.0

            ret, frame = self.capture.read()
            if not ret or frame is None:
                # handle camera drop
                try:
                    self.capture.release()
                except Exception:
                    pass
                self.capture = None
                time.sleep(0.2)
                continue

            # optional resizing
            if FRAME_WIDTH or FRAME_HEIGHT:
                h, w = frame.shape[:2]
                new_w = FRAME_WIDTH if FRAME_WIDTH else w
                new_h = FRAME_HEIGHT if FRAME_HEIGHT else h
                frame = cv2.resize(frame, (new_w, new_h))

            with self.lock:
                self.frame = frame

            # sleep to limit read rate (helps CPU)
            time.sleep(1.0 / self.fps)

        # cleanup
        try:
            if self.capture:
                self.capture.release()
        except Exception:
            pass

    def get_frame(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.stopped.set()
        self.thread.join(timeout=2.0)


# Simple token auth (Bearer)
@auth.verify_token
def verify_token(token):
    return token in TOKENS

# generator that yields MJPEG frames
def mjpeg_generator(cam: CameraStreamer):
    while True:
        frame = cam.get_frame()
        if frame is None:
            # send a small placeholder image (1x1) or sleep
            time.sleep(0.05)
            continue

        # encode as JPEG
        ret, jpeg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ret:
            time.sleep(0.01)
            continue
        data = jpeg.tobytes()
        # multipart response format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n'
               b'Content-Length: ' + f"{len(data)}".encode() + b'\r\n'
               b'\r\n' + data + b'\r\n')
        # small sleep to control bandwidth
        time.sleep(0.001)

# detect object by YOLO
def generate_frame(cap :CameraStreamer):
    while True:
        frame = cap.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue

        results = model(frame, verbose=False)
        r = results[0]
        annotated_frame = r.plot()

        detected_classes = []
        for box in r.boxes:
            conf = float(box.conf[0]) if hasattr(box.conf, "__len__") else float(box.conf)
            cls_id = int(box.cls[0]) if hasattr(box.cls, "__len__") else int(box.cls)
            if conf < MIN_CONFIDENCE:
                continue
            label = model.model.names[cls_id]
            detected_classes.append(label)

        now = time.time()
        for label in detected_classes:
            last = last_seen.get(label, 0)
            if now - last >= COOLDOWN_SECONDS:
                last_seen[label] = now
                print(f"[ALERT] New object detected: {label}")

                # Save snapshot
                ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
                img_name = f"{label}_{ts}.jpg"
                img_path = os.path.join(ALERT_DIR, img_name)
                cv2.imwrite(img_path, annotated_frame)

                # Prepare image bytes for email
                _, jpg = cv2.imencode(".jpg", annotated_frame)
                img_bytes = jpg.tobytes()

                subject = f"Object detected: {label}"
                body = f"A new object '{label}' detected at {ts}."
                threading.Thread(
                    target=send_email_with_attachment,
                    args=(subject, body, img_bytes, img_name),
                    daemon=True
                ).start()

        # Stream annotated frame
        _, jpeg = cv2.imencode(".jpg", annotated_frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")

def send_email_with_attachment(subject, body, img_bytes, img_filename="snapshot.jpg"):
    msg = EmailMessage()
    msg["From"] = EMAIL_FROM
    msg["To"] = EMAIL_TO
    msg["Subject"] = subject
    msg.set_content(body)
    msg.add_attachment(img_bytes, maintype="image", subtype="jpeg", filename=img_filename)

    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as smtp:
            smtp.starttls()
            smtp.login(SMTP_USERNAME, SMTP_PASSWORD)
            smtp.send_message(msg)
        print(f"[EMAIL] Alert sent: {subject}")
    except Exception as e:
        print("[EMAIL] Failed to send:", e)

@app.route('/')
def index():
    url = "/token"
    return f"""
    <h3>Simple MJPEG Proxy</h3>
    <p>Stream path: <code>/stream?token=YOUR_TOKEN</code></p>
    <p>Obtain a token at <code>/token</code> (one-time demo)</p>
    <a href="{url}">Remote</a>
    """

@app.route('/token', methods=['POST', 'GET'])
def issue_token():
    # In real deployment, restrict who can issue tokens (auth)
    token = secrets.token_urlsafe(24)
    TOKENS.add(token)
    # optionally set TTL: not implemented here
    return jsonify({"token": token, "stream_url_example": f"/stream?token={token}"}), 201

@app.route('/stream')
def stream():
    token = request.args.get('token', None)
    if token is None:
        # also accept Authorization header (Bearer)
        auth_header = request.headers.get('Authorization', '')
        if auth_header.startswith('Bearer '):
            token = auth_header.split(' ', 1)[1]

    if token is None or token not in TOKENS:
        abort(401, description="Missing or invalid token. Get token at /token")

    # remove token if you want single-use
    # TOKENS.discard(token)

    # stream as multipart MJPEG
    # return Response(mjpeg_generator(cam), mimetype='multipart/x-mixed-replace; boundary=frame')
    return Response(generate_frame(cam), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/health')
def health():
    f = cam.get_frame()
    return jsonify({"ok": f is not None})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="0",
                        help="Camera source: 0 or path or rtsp url")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cam = CameraStreamer(src=src, fps=args.fps).start()

    # For production: run with gunicorn and behind nginx for TLS.
    app.run(host=args.host, port=args.port, threaded=True)
