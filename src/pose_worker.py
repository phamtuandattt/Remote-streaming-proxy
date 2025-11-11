# pose_worker.py
import threading
import queue
import numpy as np
# import mediapipe as mp
import cv2
import time

class PoseWorker:
    """
    Consumes frames (frame, ts, id) from in_queue, runs MediaPipe pose,
    and puts results into out_queue as dicts.
    """
    def __init__(self, in_queue, out_queue, model_complexity=1, min_det=0.5, min_track=0.5):
        self.in_q = in_queue
        self.out_q = out_queue
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(static_image_mode=False,
                                      model_complexity=model_complexity,
                                      min_detection_confidence=min_det,
                                      min_tracking_confidence=min_track)
        self.draw_utils = mp.solutions.drawing_utils

    def start(self):
        self.thread.start()
        return self

    def _get_bbox_from_landmarks(self, lmks, w, h):
        xs = [l.x for l in lmks]
        ys = [l.y for l in lmks]
        if not xs or not ys:
            return None
        x1 = max(0, min(xs)) * w
        y1 = max(0, min(ys)) * h
        x2 = min(1, max(xs)) * w
        y2 = min(1, max(ys)) * h
        return int(x1), int(y1), int(x2), int(y2)

    def _worker(self):
        while not self.stopped.is_set():
            item = None
            try:
                item = self.in_q.get(timeout=0.2)
            except queue.Empty:
                continue

            frame, ts, fid = item
            # Preprocess (MediaPipe expects RGB)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.pose.process(rgb)
            result = {
                "frame": frame,        # original BGR frame
                "timestamp": ts,
                "frame_id": fid,
                "pose_landmarks": None,
                "bbox": None,
                "pose_score": 0.0
            }

            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                h, w = frame.shape[:2]
                bbox = self._get_bbox_from_landmarks(lm, w, h)
                # convert landmarks to np.array shape (N,3)
                keypoints = np.array([[p.x * w, p.y * h, p.visibility] for p in lm], dtype=np.float32)
                result.update({
                    "pose_landmarks": keypoints,
                    "bbox": bbox,
                    # simple proxy for pose confidence:
                    "pose_score": float(np.mean([p.visibility for p in lm]))
                })
            # push to out queue (non-blocking preferred)
            try:
                self.out_q.put_nowait(result)
            except queue.Full:
                # if full, drop oldest
                try:
                    _ = self.out_q.get_nowait()
                    self.out_q.put_nowait(result)
                except queue.Empty:
                    pass

    def stop(self):
        self.stopped.set()
        self.thread.join(timeout=2.0)
        try:
            self.pose.close()
        except Exception:
            pass
