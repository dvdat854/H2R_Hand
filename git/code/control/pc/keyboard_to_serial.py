import time
import serial
import keyboard

PORT = "COM5"
BAUD = 9600            # phải trùng Serial.begin(9600) trong Arduino
KET_THUC_DONG = "\n"   # code Arduino đọc đến ký tự xuống dòng

# ---------------- Phím ngón: ấn gửi 1 lần, thả gửi 1 lần ----------------
PHIM = {
    "q": "1",
    "w": "2",
    "e": "3",
    "r": "4",
    "space": "5",
}

# ---------------- Cổ tay (kênh 14 = f, kênh 15 = r) ----------------
GOC_MIN = 10           # giới hạn góc f và r
GOC_MAX = 170
GOC_BAN_DAU = 10       # góc mặc định khi khởi động
BUOC_MIN = 1           # giới hạn bước a
BUOC_MAX = 100
CHO_PHEP_LAP_MUI_TEN = True   # True: giữ phím mũi tên thì góc tiếp tục đổi; False: mỗi lần ấn chỉ đổi 1 lần

goc_f = GOC_BAN_DAU    # góc hiện tại của kênh 14 (lệnh faaa)
goc_r = GOC_BAN_DAU    # góc hiện tại của kênh 15 (lệnh rbbb)
buoc = 1               # a: số độ đổi mỗi lần ấn mũi tên (1-20)

dang_nhan = set()      # các phím đang giữ, để bỏ qua lặp phím (auto-repeat)

ser = serial.Serial(PORT, BAUD, timeout=0.05)
time.sleep(2)          # Arduino Uno tự reset khi mở cổng COM, chờ khởi động xong


def gui_chuoi(chuoi, ly_do):
    ser.write((chuoi + KET_THUC_DONG).encode())
    print(f"{ly_do}: gui '{chuoi}'")


def kep(x, lo, hi):
    return max(lo, min(hi, x))


def gui_f():
    gui_chuoi(f"f{goc_f:03d}", "kenh 14")


def gui_r():
    gui_chuoi(f"r{goc_r:03d}", "kenh 15")


# gửi góc mặc định ngay khi khởi động
gui_f()
gui_r()
print(f"Da mo {PORT}. q w e r space: ngon 1-5.")
print("Mui ten trai/phai: r giam/tang. Mui ten len/xuong: f giam/tang.")
print(f"Phim ',' ('<') giam a, phim '.' ('>') tang a. Hien tai a = {buoc}. ESC de thoat.")


def xu_ly(event):
    global goc_f, goc_r, buoc
    ten = event.name

    # ---------- phím ngón ----------
    if ten in PHIM:
        if event.event_type == keyboard.KEY_DOWN:
            if ten in dang_nhan:           # phím đang giữ, hệ điều hành lặp lại -> bỏ qua
                return
            dang_nhan.add(ten)
            gui_chuoi(PHIM[ten], f"{ten} an")    # sườn lên
        elif event.event_type == keyboard.KEY_UP:
            if ten not in dang_nhan:
                return
            dang_nhan.discard(ten)
            gui_chuoi(PHIM[ten], f"{ten} tha")   # sườn xuống
        return

    # các phím còn lại chỉ xử lý khi ấn xuống
    if event.event_type != keyboard.KEY_DOWN:
        if ten in dang_nhan:
            dang_nhan.discard(ten)
        return

    # bỏ qua lặp phím nếu không cho phép lặp
    if not CHO_PHEP_LAP_MUI_TEN:
        if ten in dang_nhan:
            return
        dang_nhan.add(ten)

    # ---------- mũi tên: đổi góc ----------
    if ten == "left":
        goc_r = kep(goc_r - buoc, GOC_MIN, GOC_MAX)
        gui_r()
    elif ten == "right":
        goc_r = kep(goc_r + buoc, GOC_MIN, GOC_MAX)
        gui_r()
    elif ten == "up":
        goc_f = kep(goc_f - buoc, GOC_MIN, GOC_MAX)
        gui_f()
    elif ten == "down":
        goc_f = kep(goc_f + buoc, GOC_MIN, GOC_MAX)
        gui_f()

    # ---------- < > : đổi bước a ----------
    elif ten == ",":
        buoc = kep(buoc - 1, BUOC_MIN, BUOC_MAX)
        print(f"Buoc a = {buoc}")
    elif ten == ".":
        buoc = kep(buoc + 1, BUOC_MIN, BUOC_MAX)
        print(f"Buoc a = {buoc}")


keyboard.hook(xu_ly)

try:
    while not keyboard.is_pressed("esc"):
        # in phản hồi từ Arduino (nếu có)
        while ser.in_waiting:
            print("Arduino:", ser.readline().decode(errors="ignore").strip())
        time.sleep(0.01)
finally:
    keyboard.unhook_all()
    ser.close()
    print("Da dong cong COM.")