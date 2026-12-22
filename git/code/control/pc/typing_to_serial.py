import time
import serial
import keyboard

PORT = "COM5"
BAUD = 9600            # phải trùng Serial.begin(9600) trong Arduino
KET_THUC_DONG = "\n"   # Arduino đọc đến '\n'

# ---------------- Bản đồ gõ 10 ngón (không phân biệt tay trái/phải) ----------------
# ngón út = "1", áp út = "2", giữa = "3", trỏ = "4", cái = "5"
NGON = {
    "1": ("ngon ut", [
        "q", "a", "z", "1", "`", "tab", "caps lock", "shift", "left shift", "ctrl", "left ctrl",   # tay trái
        "0", "p", ";", "/", "-", "=", "[", "]", "'", "\\", "enter", "backspace",                    # tay phải
        "right shift", "right ctrl",
    ]),
    "2": ("ngon ap ut", ["w", "s", "x", "2", "o", "l", "."]),
    "3": ("ngon giua",  ["e", "d", "c", "3", "i", "k", ","]),
    "4": ("ngon tro",   ["r", "f", "v", "t", "g", "b", "4", "5",      # tay trái
                         "u", "j", "m", "y", "h", "n", "6", "7"]),    # tay phải
    "5": ("ngon cai",   ["space", "alt", "right alt", "alt gr"]),
}

# phím -> ký tự gửi xuống
PHIM_SANG_NGON = {}
for ky_tu, (ten, danh_sach) in NGON.items():
    for phim in danh_sach:
        PHIM_SANG_NGON[phim] = ky_tu

# các phím đang giữ của từng ngón (một ngón có thể đang giữ nhiều phím, ví dụ r rồi f)
dang_giu = {ky_tu: set() for ky_tu in NGON}

ser = serial.Serial(PORT, BAUD, timeout=0.05)
time.sleep(2)          # Arduino Uno tự reset khi mở cổng COM, chờ khởi động xong
print(f"Da mo {PORT}. Go phim nhu go 10 ngon. ESC de thoat.")


def gui(ky_tu, ly_do):
    ser.write((ky_tu + KET_THUC_DONG).encode())
    print(f"{ly_do} ({NGON[ky_tu][0]}): gui '{ky_tu}'")


def xu_ly(event):
    ten = (event.name or "").lower()
    ky_tu = PHIM_SANG_NGON.get(ten)
    if ky_tu is None:
        return

    tap = dang_giu[ky_tu]
    if event.event_type == keyboard.KEY_DOWN:
        if ten in tap:                 # phím đang giữ, hệ điều hành lặp lại -> bỏ qua
            return
        truoc_do_roi = (len(tap) == 0)
        tap.add(ten)
        if truoc_do_roi:               # ngón chuyển từ "không phím nào" sang "có phím": sườn lên
            gui(ky_tu, f"{ten} an")
    elif event.event_type == keyboard.KEY_UP:
        if ten not in tap:
            return
        tap.discard(ten)
        if len(tap) == 0:              # ngón không còn giữ phím nào: sườn xuống
            gui(ky_tu, f"{ten} tha")


keyboard.hook(xu_ly)

try:
    while not keyboard.is_pressed("esc"):
        while ser.in_waiting:          # in phản hồi từ Arduino (nếu có)
            print("Arduino:", ser.readline().decode(errors="ignore").strip())
        time.sleep(0.01)
finally:
    keyboard.unhook_all()
    # nếu thoát lúc ngón nào đang đóng, gửi thêm 1 lần để Arduino mở lại (đồng bộ trạng thái)
    for ky_tu, tap in dang_giu.items():
        if tap:
            gui(ky_tu, "thoat chuong trinh")
    time.sleep(0.1)
    ser.close()
    print("Da dong cong COM.")