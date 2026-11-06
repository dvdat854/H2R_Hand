
import cv2
import numpy as np

# Mở hai camera
cap1 = cv2.VideoCapture(0)
cap2 = cv2.VideoCapture(1)

# Thiết lập độ phân giải cho hai camera
width = 640
height = 480

for cap in (cap1, cap2):
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

# Kiểm tra camera
if not cap1.isOpened():
    print("Không thể mở camera 0")

if not cap2.isOpened():
    print("Không thể mở camera 1")

if not cap1.isOpened() or not cap2.isOpened():
    cap1.release()
    cap2.release()
    raise SystemExit("Vui lòng kiểm tra kết nối camera.")

try:
    while True:
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        if not ret1 or not ret2:
            print("Không đọc được hình ảnh từ camera.")
            break

        # Đưa hai ảnh về cùng kích thước
        frame1 = cv2.resize(frame1, (width, height))
        frame2 = cv2.resize(frame2, (width, height))

        # Ghi nhãn camera
        cv2.putText(
            frame1, "Camera 1",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )

        cv2.putText(
            frame2, "Camera 2",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )

        # Ghép hai ảnh theo chiều ngang
        combined = np.hstack((frame1, frame2))

        cv2.imshow("Dual Camera View", combined)

        # Nhấn Q hoặc ESC để thoát
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

finally:
    cap1.release()
    cap2.release()
    cv2.destroyAllWindows()
