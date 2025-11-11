# capture.py
import cv2
import time
import threading
import queue

class VideoCaptureThread:
    """
    Threaded capture that reads frames and pushes (frame, ts, frame_id) into a queue.
    Supports webcam (int) and RTSP/URL strings. Reconnects on failures.
    """
    def __init__(self, src=0, queue_size=128, name="capture"):
        self.src = src
        self.q = queue.Queue(maxsize=queue_size)
        self.stopped = threading.Event()
        self.name = name
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.cap = None
        self.frame_id = 0

    def start(self):
        self.thread.start()
        return self

    def _open(self):
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)  # FFMPEG backend often more robust for RTSP
        # Optionally set camera params
        # self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        # self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # self.cap.set(cv2.CAP_PROP_FPS, 30)
        return self.cap.isOpened()

    def _reader(self):
        retry_delay = 1.0
        while not self.stopped.is_set():
            if self.cap is None or not self.cap.isOpened():
                ok = self._open()
                if not ok:
                    # Failed to open - wait then retry
                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 10.0)
                    continue
                else:
                    retry_delay = 1.0

            ret, frame = self.cap.read()
            timestamp = time.monotonic()
            if not ret or frame is None:
                # Camera dropout - close and retry
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
                time.sleep(0.2)
                continue

            self.frame_id += 1
            item = (frame, timestamp, self.frame_id)

            # If queue full, drop oldest frame to keep latest
            try:
                self.q.put(item, timeout=0.01)
            except queue.Full:
                try:
                    _ = self.q.get_nowait()  # drop one
                    self.q.put_nowait(item)
                except queue.Empty:
                    pass

        # cleanup
        if self.cap:
            self.cap.release()

    def read(self, timeout=0.1):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        self.stopped.set()
        self.thread.join(timeout=2.0)
