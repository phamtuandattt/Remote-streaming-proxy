
from ultralytics import YOLO
import cv2

# 1. Khởi tạo mô hình YOLO
# Tải mô hình yolo11.pt. Thay thế bằng mô hình tùy chỉnh đã huấn luyện.
model = YOLO('yolo11n.pt')

# 2. Mở kết nối đến webcam
# Sử dụng '0' cho webcam mặc định của máy tính.
# Nếu có nhiều camera, có thể thử '1', '2',...
# cap = cv2.VideoCapture(0)
cap = cv2.VideoCapture("https://192.168.1.47:8080/video")

# Kiểm tra xem webcam có mở thành công không
if not cap.isOpened():
    print("Không thể mở webcam.")
    exit()

# 3. Vòng lặp để xử lý từng khung hình từ webcam
while True:
    # Đọc một khung hình từ webcam
    ret, frame = cap.read()

    # Nếu không đọc được khung hình, thoát khỏi vòng lặp
    if not ret:
        print("Không thể đọc khung hình từ webcam.")
        break

    # 4. Thực hiện nhận diện đối tượng trên khung hình
    # Hàm predict sẽ trả về kết quả nhận diện.
    # Sử dụng 'stream=True' để xử lý từng khung hình một cách hiệu quả.
    results = model.predict(source=frame, stream=True)

    # 5. Xử lý và hiển thị kết quả
    for r in results:
        # Lấy hình ảnh đã được vẽ các hộp giới hạn (bounding box) và nhãn
        annotated_frame = r.plot()

        # Hiển thị khung hình đã được nhận diện
        cv2.imshow('YOLOv11 Object Detection', annotated_frame)

    # 6. Thoát khỏi chương trình khi nhấn phím 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 7. Dọn dẹp
# Giải phóng webcam và đóng tất cả cửa sổ
cap.release()
cv2.destroyAllWindows()


# # TEST 
# import cv2
# import mediapipe as mp
# import tensorflow as tf
# import torch

# print("OpenCV version:", cv2.__version__)

# cap = cv2.VideoCapture(0)
# print("Camera opened:", cap.isOpened())
# cap.release()

# print("MediaPipe version:", mp.__version__)


# print("TF version:", tf.__version__)
# print("GPUs:", tf.config.list_physical_devices('GPU'))

# print("Torch version:", torch.__version__)
# print("CUDA available:", torch.cuda.is_available())



# # main.py
# import queue, collections, cv2, time, os
# from capture import VideoCaptureThread
# from pose_worker import PoseWorker

# def save_clip(buffer, out_path, fps=15):
#     # buffer: list of (frame, ts, fid) tuples in BGR
#     if not buffer:
#         return
#     h, w = buffer[0][0].shape[:2]
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
#     for frame, ts, fid in buffer:
#         writer.write(frame)
#     writer.release()

# def main():
#     src = 0  # replace with RTSP URL string for IP camera
#     cap = VideoCaptureThread(src=src, queue_size=256).start()
#     pose_out_q = queue.Queue(maxsize=256)
#     pose_worker = PoseWorker(cap.q, pose_out_q).start()

#     # Circular buffer for last N seconds
#     buffer_seconds = 6
#     target_fps = 15
#     max_frames = buffer_seconds * target_fps
#     circ_buffer = collections.deque(maxlen=max_frames)  # holds (frame,ts,fid)

#     try:
#         while True:
#             # Try to get latest pose result (non-blocking loop)
#             try:
#                 res = pose_out_q.get(timeout=0.5)
#             except queue.Empty:
#                 res = None

#             # Fill circular buffer with raw frames from capture (pull asap)
#             # Note: we prefer latest frames, so read from capture queue directly
#             item = cap.read(timeout=0.01)
#             if item:
#                 frame, ts, fid = item
#                 circ_buffer.append((frame.copy(), ts, fid))

#             # If pose result available, use it for visualization & decision
#             if res:
#                 frame = res["frame"]
#                 ts = res["timestamp"]
#                 fid = res["frame_id"]
#                 kp = res["pose_landmarks"]
#                 bbox = res["bbox"]

#                 # Visualization: draw bbox & keypoints
#                 vis = frame.copy()
#                 if bbox:
#                     x1,y1,x2,y2 = bbox
#                     cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 2)
#                 if kp is not None:
#                     for x,y,v in kp:
#                         if v > 0.3:
#                             cv2.circle(vis, (int(x),int(y)), 3, (0,0,255), -1)

#                 cv2.putText(vis, f"fid:{fid} ts:{ts:.2f} score:{res['pose_score']:.2f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),1)
#                 cv2.imshow("pipeline", vis)

#             # Key press handling
#             k = cv2.waitKey(1) & 0xFF
#             if k == ord('q'):
#                 break
#             if k == ord('s'):
#                 # simulate alert: save clip
#                 os.makedirs("clips", exist_ok=True)
#                 out_file = f"clips/clip_{int(time.time())}.mp4"
#                 save_clip(list(circ_buffer), out_file, fps=target_fps)
#                 print("Saved clip:", out_file)

#     finally:
#         cap.stop()
#         pose_worker.stop()
#         cv2.destroyAllWindows()

# if __name__ == "__main__":
#     main()
