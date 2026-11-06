
import cv2
import time
import re
from pathlib import Path
from datetime import datetime

# =========================================================
# 1. CAU HINH
# =========================================================

BASE_DIR = Path(r"D:\0_HT\A_DATN\SF2026_H2R_Hand\DATA")

# Chi so camera: neu camera khong mo dung, thu doi 0 va 1
CAMERA_IDS = {
    0: 0,
    1: 1,
}

# Do phan giai yeu cau
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Chu ky chup anh
CAPTURE_INTERVAL = 0.5

# Dinh dang anh: .jpg hoac .png
IMAGE_EXTENSION = ".jpg"

# Chat luong JPG: 0-100
JPEG_QUALITY = 95

# =========================================================
# 2. THU MUC LUU ANH
# =========================================================

CAMERA_DIRS = {
    0: BASE_DIR / "camera_0",
    1: BASE_DIR / "camera_1",
}


def get_next_image_number(folder):
    """
    Tim so tiep theo dua tren so lon nhat trong folder.
    Vi du: da co 1.jpg den 10.jpg -> tra ve 11.
    """
    folder.mkdir(parents=True, exist_ok=True)

    pattern = re.compile(r"^(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)
    numbers = []

    for file in folder.iterdir():
        if not file.is_file():
            continue

        match = pattern.match(file.name)
        if match:
            numbers.append(int(match.group(1)))

    return max(numbers, default=0) + 1


# =========================================================
# 3. MO CAMERA
# =========================================================

def open_camera(camera_id):
    """
    Mo camera va yeu cau do phan giai.
    """
    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        raise RuntimeError(
            f"Khong mo duoc camera ID {camera_id}"
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # Doc thu mot frame
    success, frame = cap.read()

    if not success or frame is None:
        cap.release()
        raise RuntimeError(
            f"Mo duoc camera {camera_id} nhung khong doc duoc anh"
        )

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(
        f"Camera ID {camera_id}: "
        f"yeu cau {FRAME_WIDTH}x{FRAME_HEIGHT}, "
        f"thuc te {actual_width}x{actual_height}"
    )

    return cap


# =========================================================
# 4. HAM HIEN THI HAI CAMERA
# =========================================================

def resize_to_height(frame, target_height):
    """
    Dua hai khung hinh ve cung chieu cao de ghep hien thi.
    Khong thay doi anh goc duoc luu.
    """
    height, width = frame.shape[:2]

    if height == target_height:
        return frame

    target_width = int(width * target_height / height)

    return cv2.resize(
        frame,
        (target_width, target_height)
    )


# =========================================================
# 5. CHUONG TRINH CHINH
# =========================================================

def main():
    # Tao thu muc neu chua ton tai
    for folder in CAMERA_DIRS.values():
        folder.mkdir(parents=True, exist_ok=True)

    cameras = {}

    try:
        # Mo ca hai camera
        for camera_index, physical_id in CAMERA_IDS.items():
            cameras[camera_index] = open_camera(physical_id)

    except Exception as error:
        print(f"LOI MO CAMERA: {error}")

        for cap in cameras.values():
            cap.release()

        return

    # Lay so thu tu tiep theo cua tung camera
    counters = {
        camera_index: get_next_image_number(folder)
        for camera_index, folder in CAMERA_DIRS.items()
    }

    saving = False
    last_capture_time = 0.0

    window_name = "Dual Camera - Hand Dataset Capture"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("\n========================================")
    print("CHUONG TRINH THU THAP ANH BAN TAY")
    print("========================================")
    print(f"Thu muc: {BASE_DIR}")
    print(f"Chu ky chup: {CAPTURE_INTERVAL} giay")
    print(f"Camera 0: anh tiep theo {counters[0]}")
    print(f"Camera 1: anh tiep theo {counters[1]}")
    print("----------------------------------------")
    print("SPACE : Bat dau / dung luu anh")
    print("Q / ESC : Thoat chuong trinh")
    print("========================================\n")

    try:
        while True:

            # ---------------------------------------------
            # A. DOC FRAME TU HAI CAMERA
            # ---------------------------------------------

            frames = {}
            read_success = True

            for camera_index, cap in cameras.items():
                success, frame = cap.read()

                if not success or frame is None:
                    read_success = False
                    break

                frames[camera_index] = frame

            if not read_success:
                print("Canh bao: khong doc duoc frame tu camera.")

                key = cv2.waitKey(10) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    break

                continue

            # ---------------------------------------------
            # B. HIEN THI HAI CAMERA CANH NHAU
            # ---------------------------------------------

            target_height = min(
                frames[0].shape[0],
                frames[1].shape[0]
            )

            left_frame = resize_to_height(
                frames[0],
                target_height
            )

            right_frame = resize_to_height(
                frames[1],
                target_height
            )

            display_frame = cv2.hconcat([
                left_frame,
                right_frame
            ])

            # Hien thi trang thai luu anh
            if saving:
                status_text = "STATUS: CAPTURING"
                status_color = (0, 0, 255)
            else:
                status_text = "STATUS: PAUSED"
                status_color = (0, 255, 0)

            cv2.putText(
                display_frame,
                status_text,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                status_color,
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                display_frame,
                "SPACE: Start/Stop | Q: Quit",
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                display_frame,
                f"Camera 0 next: {counters[0]}",
                (15, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                display_frame,
                f"Camera 1 next: {counters[1]}",
                (left_frame.shape[1] + 15, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
                cv2.LINE_AA
            )

            # ---------------------------------------------
            # C. TU DONG LUU ANH MOI 0.5 GIAY
            # ---------------------------------------------

            current_time = time.monotonic()

            if (
                saving
                and current_time - last_capture_time
                >= CAPTURE_INTERVAL
            ):
                timestamp = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S.%f"
                )[:-3]

                # Luu hai anh trong cung mot chu ky
                for camera_index in (0, 1):

                    folder = CAMERA_DIRS[camera_index]

                    image_path = (
                        folder
                        / f"{counters[camera_index]}{IMAGE_EXTENSION}"
                    )

                    if IMAGE_EXTENSION.lower() in (".jpg", ".jpeg"):
                        save_params = [
                            cv2.IMWRITE_JPEG_QUALITY,
                            JPEG_QUALITY
                        ]
                    else:
                        save_params = []

                    success = cv2.imwrite(
                        str(image_path),
                        frames[camera_index],
                        save_params
                    )

                    if success:
                        print(
                            f"[{timestamp}] "
                            f"Camera {camera_index}: "
                            f"{image_path.name}"
                        )

                        counters[camera_index] += 1

                    else:
                        print(
                            f"LOI: Khong luu duoc {image_path}"
                        )

                last_capture_time = current_time

            # ---------------------------------------------
            # D. HIEN THI CUA SO
            # ---------------------------------------------

            cv2.imshow(window_name, display_frame)

            # ---------------------------------------------
            # E. NHAN PHIM DIEU KHIEN
            # ---------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key == 32:  # SPACE
                saving = not saving

                if saving:
                    # Cho phep luu ngay khi bat dau
                    last_capture_time = 0.0
                    print("\n>>> BAT DAU TU DONG LUU ANH\n")

                else:
                    print("\n>>> DA DUNG LUU ANH\n")

            elif key in (ord("q"), ord("Q"), 27):
                break

    finally:
        # Luon giai phong camera khi thoat
        for cap in cameras.values():
            cap.release()

        cv2.destroyAllWindows()

        print("\nDa dong camera.")
        print("Anh da luu duoc giu nguyen.")


if __name__ == "__main__":
    main()
