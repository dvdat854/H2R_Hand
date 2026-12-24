"""Gửi lệnh điều khiển bàn tay robot xuống Arduino (sketch hand_control.ino) qua cổng COM.

Đầu vào mỗi khung: fingers = [cái, trỏ, giữa, nhẫn, út] (1 = gập, 0 = duỗi) và ang = dict(yaw, pitch, roll, roll_valid) (độ).

Giao thức CỦA SKETCH (9600 baud, mỗi lệnh kết thúc bằng '\\n', mỗi lệnh điều khiển đúng MỘT động cơ):
  "1".."5"  ĐẢO trạng thái ngón (mở <-> đóng), KHÔNG phải đặt 0/1. 1 = út, 2 = nhẫn, 3 = giữa, 4 = trỏ, 5 = cái.
            -> class tự nhớ trạng thái từng ngón (sau khi Arduino khởi động tất cả ngón MỞ = 0) và chỉ gửi số ngón khi cần ĐỔI trạng thái.
  "fbbb"    servo kênh 15 (gập cổ tay lên/xuống) bbb = 010..170,  090 = giữa.   pitch  -lim_pitch..+lim_pitch -> 010..170
  "rccc"    servo kênh 16 (gập cổ tay trái/phải) ccc = 010..170,  090 = giữa.   yaw    -lim_yaw..+lim_yaw     -> 010..170
  "sXXXX"   động cơ bước quay cổ tay, XXXX = góc (độ) so với home, 0..1300:  s0 = LÒNG BÀN TAY ÚP (home), s1300 = NGỬA (180 độ bàn tay).
            Sketch BỎ QUA lệnh s khi động cơ đang chạy (trả "BAN") -> class chỉ gửi s mới sau khi nhận "XONG" của lệnh trước.
Roll của chương trình nhận dạng: 0 = úp, -90 = bắt tay, ±180 = ngửa  ->  s = 0 (úp), 650 (bắt tay), 1300 (ngửa). Quay ngược: --com_invert roll.
KHUNG TOẠ ĐỘ CỦA f, r (hand_frame=True, mặc định): hai servo f, r gắn SAU động cơ quay cổ tay nên quay theo roll. Góc yaw/pitch đo được là
  trong hệ thế giới (pitch > 0 = ngẩng lên trời, yaw > 0 = lệch sang trái), nên phải xoay ngược theo roll để ra góc trong hệ bàn tay:
      v_thế_giới = (sin yaw, cos yaw cos pitch, cos yaw sin pitch);   v_bàn_tay = Ry(-roll) . v_thế_giới
      f = atan2(vz', vy'),   r = atan2(vx', hypot(vy', vz'))
  Hệ quả: úp (roll 0) thì f, r = pitch, yaw; ngửa (roll ±180) thì f, r = -pitch, -yaw (ngược hẳn); bắt tay (roll -90) thì "ngẩng lên trời"
  thành gập trái/phải của cổ tay (r) và "lệch trái" thành gập lên/xuống (f). hand_frame=False (--com_frame world): dùng thẳng pitch/yaw thế giới.
CHỐNG NHIỄU (lớp NoiseGuard, áp dụng lên góc THÔ trước khi quy đổi):
  - Mẫu nhiễu = góc pitch/yaw vượt ngoài ±1.5 lần giới hạn, hoặc nhảy quá --com_jump độ (roll: 2.4 lần) so với giá trị đã chấp nhận ở khung trước.
  - Mẫu nhiễu bị BỎ QUA (giữ nguyên giá trị cũ, không gửi lệnh mới). Nhảy lớn mà các khung sau ổn định ở giá trị mới
    (--com_relock khung liên tiếp, lệch nhau không quá 1/3 ngưỡng nhảy) thì coi là chuyển động thật và chấp nhận.
  - --com_noise center: nếu nhiễu kéo dài --com_center_after khung mà không ổn định thì CHẠY VỀ GIỮA (f090, r090, s650) cho tới khi tín hiệu tốt trở lại.
  - Ngón: trạng thái mới phải ổn định --com_finger_stable khung liên tiếp mới gửi (tránh đảo ngón nhầm vì nhiễu).
Chỉ gửi khi giá trị ĐỔI (f, r: đổi từ --com_dz đơn vị trở lên và cách lệnh trước >= --com_min_dt giây; s: đổi từ --com_dz_s đơn vị trở lên).
Khi roll không tin cậy (dấu *) thì giữ nguyên lệnh s trước đó.
Khi mở cổng, Arduino tự reset rồi về home (chặn đến khi chạm công tắc): class chờ dòng "HOME" (tối đa boot_timeout giây) rồi mới gửi lệnh.
"""
from __future__ import annotations

import math
import time

FINGER_IDS = [5, 4, 3, 2, 1]               # thứ tự đầu vào (cái, trỏ, giữa, nhẫn, út) -> số hiệu ngón trong sketch (út = 1 ... cái = 5)
SERVO_MIN, SERVO_MAX = 10, 170
WRIST_MAX = 1300                            # s0 = ngửa ... s1300 = úp (180 độ bàn tay)


def world_to_hand(yaw: float, pitch: float, roll: float) -> tuple[float, float]:
    """(yaw, pitch) trong hệ thế giới + roll -> (yaw, pitch) trong hệ bàn tay quay theo roll (độ). Roll 0 -> không đổi."""
    yw, pt, th = math.radians(yaw), math.radians(pitch), -math.radians(roll)
    x, y, z = math.sin(yw), math.cos(yw) * math.cos(pt), math.cos(yw) * math.sin(pt)
    x2, z2 = math.cos(th) * x + math.sin(th) * z, -math.sin(th) * x + math.cos(th) * z        # Ry(-roll)
    return math.degrees(math.atan2(x2, math.hypot(y, z2))), math.degrees(math.atan2(z2, y))


def _wrap(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


class _Axis:
    """Lọc một góc: bỏ mẫu ngoài biên / nhảy quá lớn, chấp nhận lại khi giá trị mới ổn định."""

    def __init__(self, absmax, jump, relock, center_after, neutral, circular=False):
        self.absmax, self.jump, self.relock, self.center_after = absmax, jump, relock, center_after
        self.neutral, self.circular = neutral, circular
        self.last, self.bad, self.cand = None, 0, []

    def _diff(self, a, b):
        return _wrap(a - b) if self.circular else a - b

    def step(self, v: float, center: bool) -> tuple[float, bool]:
        """Trả về (giá trị dùng, mẫu_này_có_bị_loại)."""
        out_of_range = self.absmax is not None and abs(v) > self.absmax
        if not out_of_range and (self.last is None or abs(self._diff(v, self.last)) <= self.jump):
            self.last, self.bad, self.cand = v, 0, []
            return v, False
        self.bad += 1
        if out_of_range:
            self.cand = []                                      # ngoài biên: không bao giờ coi là thật
        else:                                                   # nhảy lớn: nếu các khung sau ổn định ở giá trị mới thì chấp nhận
            if self.cand and abs(self._diff(v, self.cand[0])) > self.jump / 3.0:
                self.cand = []
            self.cand.append(v)
            if len(self.cand) >= self.relock:
                self.last, self.bad, self.cand = v, 0, []
                return v, False
        if center and self.bad >= self.center_after:
            return self.neutral, True                           # nhiễu kéo dài: chạy về giữa
        return (self.last if self.last is not None else self.neutral), True


class NoiseGuard:
    """Chống nhiễu cho góc thô yaw / pitch / roll. mode: 'skip' (bỏ qua mẫu xấu) hoặc 'center' (thêm: nhiễu kéo dài thì về giữa)."""

    def __init__(self, lim_yaw=40.0, lim_pitch=80.0, mode="skip", jump=50.0, relock=6, center_after=10, out_factor=1.5):
        self.center = mode == "center"
        self.yaw = _Axis(lim_yaw * out_factor, jump, relock, center_after, 0.0)
        self.pitch = _Axis(lim_pitch * out_factor, jump, relock, center_after, 0.0)
        self.roll = _Axis(None, jump * 2.4, relock, center_after, -90.0, circular=True)    # -90 = bắt tay = giữa dải úp..ngửa
        self.rejected = 0

    def filter(self, ang: dict) -> dict:
        out = dict(ang)
        for k, ax in (("yaw", self.yaw), ("pitch", self.pitch), ("roll", self.roll)):
            if k == "roll" and not ang.get("roll_valid", True):
                continue                                        # roll không tin cậy: giữ nguyên, bộ lọc không cập nhật
            out[k], bad = ax.step(float(ang[k]), self.center)
            self.rejected += int(bad)
        return out


class ArduinoController:
    def __init__(self, port: str, baud: int = 9600, lim_yaw: float = 40.0, lim_pitch: float = 80.0,
                 invert: str = "pitch", dz: int = 2, min_dt: float = 0.05, dz_s: int = 14, wrist_max: int = WRIST_MAX,
                 finger_dt: float = 0.3, s_timeout: float = 12.0, boot_timeout: float = 30.0,
                 hand_frame: bool = True, noise: str = "skip", jump: float = 50.0, relock: int = 6, center_after: int = 10, finger_stable: int = 3,
                 terminator: str = "\n", verbose: bool = True, serial_obj=None):
        """port: 'COM5' ... hoặc 'dry' (chỉ in lệnh, không cần Arduino). invert: chuỗi chứa yaw / pitch / roll để đảo chiều."""
        self.lim_yaw, self.lim_pitch, self.wrist_max = float(lim_yaw), float(lim_pitch), int(wrist_max)
        inv = (invert or "").lower()
        self.inv_yaw, self.inv_pitch, self.inv_roll = "yaw" in inv, "pitch" in inv, "roll" in inv
        self.dz, self.dz_s, self.min_dt, self.finger_dt = int(dz), int(dz_s), float(min_dt), float(finger_dt)
        self.s_timeout, self.term, self.verbose = float(s_timeout), terminator, verbose
        self.fstate = {fid: 0 for fid in FINGER_IDS}      # trạng thái từng ngón mà Arduino đang giữ (0 = mở sau khi khởi động)
        self.last: dict[str, int] = {}                    # giá trị f, r, s đã gửi gần nhất
        self.t_last: dict[str, float] = {}
        self.hand_frame = bool(hand_frame)
        self.s_busy, self.s_t = False, 0.0
        self.guard = None if noise == "off" else NoiseGuard(self.lim_yaw, self.lim_pitch, noise, jump, relock, center_after)
        self.finger_stable, self.fcnt = max(1, int(finger_stable)), {fid: 0 for fid in FINGER_IDS}
        self.sent = 0
        self._rx = b""
        self.ser = serial_obj
        self.dry = serial_obj is None and port.lower() in ("dry", "dryrun", "none")
        if self.ser is None and not self.dry:
            try:
                import serial
            except ImportError:
                raise SystemExit("Thiếu thư viện pyserial. Cài: pip install pyserial")
            try:
                self.ser = serial.Serial(port, baud, timeout=0, write_timeout=1.0)
            except Exception as e:                        # noqa: BLE001
                raise SystemExit(f"Không mở được cổng {port}: {e}")
            print(f"Đã mở {port} @ {baud}. Chờ Arduino khởi động và về home (tối đa {boot_timeout:.0f} s)...")
            self._wait_home(boot_timeout)
        elif self.dry:
            print("Chế độ COM thử (dry): chỉ in lệnh, không gửi.")

    # ------------------------------------------------------------------ nhận phản hồi từ Arduino
    def _lines(self):
        if self.ser is None:
            return []
        try:
            n = self.ser.in_waiting
            if n:
                self._rx += self.ser.read(n)
        except Exception:                                 # noqa: BLE001
            return []
        parts = self._rx.replace(b"\r", b"\n").split(b"\n")
        self._rx = parts.pop()                            # phần dở dang chưa đủ dòng
        return [p.decode("ascii", "replace").strip() for p in parts if p.strip()]

    def _wait_home(self, timeout):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            for ln in self._lines():
                if self.verbose:
                    print("ARD <", ln)
                if ln.startswith("HOME"):
                    print("Arduino sẵn sàng.")
                    return
            time.sleep(0.05)
        print("Cảnh báo: chưa thấy dòng HOME từ Arduino (kiểm tra công tắc home / baud). Vẫn tiếp tục.")

    def _poll(self):
        for ln in self._lines():
            if ln.startswith("XONG"):
                self.s_busy = False
            elif ln.startswith("BAN"):                    # lệnh s bị bỏ vì đang chạy -> gửi lại giá trị mới nhất ở khung sau
                self.last.pop("s", None)
                self.s_busy = False
            if self.verbose and not ln.replace(" ", "").isdigit():
                print("ARD <", ln, flush=True)

    # ------------------------------------------------------------------ quy đổi (hàm thuần, dễ kiểm thử)
    @staticmethod
    def _span(v: float, lim: float, invert: bool) -> int:
        u = (max(-lim, min(lim, v)) + lim) / (2.0 * lim)           # 0..1
        if invert:
            u = 1.0 - u
        return int(round(SERVO_MIN + u * (SERVO_MAX - SERVO_MIN)))

    def pitch_value(self, pitch: float) -> int:
        return self._span(pitch, self.lim_pitch, self.inv_pitch)

    def yaw_value(self, yaw: float) -> int:
        return self._span(yaw, self.lim_yaw, self.inv_yaw)

    def roll_value(self, roll: float) -> int:
        """roll (độ): 0 úp ... ±180 ngửa -> s = 0 (úp) ... wrist_max (ngửa). Roll > 90 coi là ngửa; roll dương nhỏ (quá úp) kẹp về úp."""
        deg = -roll if roll <= 90.0 else 360.0 - roll              # độ đã xoay từ lòng bàn tay úp theo hướng ngửa
        deg = max(0.0, min(180.0, deg))
        if self.inv_roll:
            deg = 180.0 - deg
        return int(round(deg / 180.0 * self.wrist_max))

    def targets(self, fingers, ang) -> dict:
        """Trạng thái mong muốn: {'n<id>': 0/1, 'f': .., 'r': .., 's': .. (không có nếu roll không tin cậy)}."""
        t = {f"n{fid}": (1 if int(st) else 0) for fid, st in zip(FINGER_IDS, fingers)}
        t["f"], t["r"] = self.pitch_value(ang["pitch"]), self.yaw_value(ang["yaw"])
        if ang.get("roll_valid", True):
            t["s"] = self.roll_value(ang["roll"])
        return t

    # ------------------------------------------------------------------ gửi
    def update(self, fingers, ang) -> list[str]:
        """Gọi mỗi khung. Chỉ gửi những động cơ cần đổi. Trả về danh sách lệnh đã gửi."""
        self._poll()
        now = time.perf_counter()
        if self.guard is not None:
            ang = self.guard.filter(ang)                          # chống nhiễu trên góc thô (hệ thế giới)
        if self.hand_frame:                                       # f, r quay theo roll: đổi sang hệ bàn tay
            ang = dict(ang)
            ang["yaw"], ang["pitch"] = world_to_hand(ang["yaw"], ang["pitch"], ang["roll"])
        tg, sent = self.targets(fingers, ang), []
        for fid in FINGER_IDS:                                    # ngón: sketch ĐẢO trạng thái nên chỉ gửi khi cần đổi, và phải ổn định vài khung
            want = tg[f"n{fid}"]
            self.fcnt[fid] = self.fcnt[fid] + 1 if want != self.fstate[fid] else 0
            if self.fcnt[fid] >= self.finger_stable and now - self.t_last.get(f"n{fid}", -1e9) >= self.finger_dt:
                self._write(str(fid)); self.fstate[fid] = want; self.t_last[f"n{fid}"] = now; self.fcnt[fid] = 0; sent.append(str(fid))
        for key, fmt in (("f", "f{:03d}"), ("r", "r{:03d}")):    # servo cổ tay
            v, prev = tg[key], self.last.get(key)
            if prev is None or (abs(v - prev) >= self.dz and now - self.t_last.get(key, 0.0) >= self.min_dt):
                self._write(fmt.format(v)); self.last[key], self.t_last[key] = v, now; sent.append(fmt.format(v))
        if "s" in tg:                                             # động cơ bước: chỉ gửi khi rảnh
            if self.s_busy and now - self.s_t > self.s_timeout:
                self.s_busy = False                              # quá lâu không thấy XONG: thôi chờ
            v, prev = tg["s"], self.last.get("s")
            if not self.s_busy and (prev is None or abs(v - prev) >= self.dz_s):
                self._write(f"s{v}"); self.last["s"], self.s_t = v, now; sent.append(f"s{v}")
                self.s_busy = not self.dry                        # dry: coi như xong ngay
        return sent

    def _write(self, cmd: str):
        self.sent += 1
        if self.ser is not None:
            try:
                self.ser.write((cmd + self.term).encode("ascii"))
            except Exception as e:                      # noqa: BLE001
                print("Lỗi ghi COM:", e)
        if self.verbose:
            print("COM >", cmd, flush=True)

    def close(self):
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:                           # noqa: BLE001
                pass
        print(f"Đã gửi {self.sent} lệnh xuống Arduino.")


if __name__ == "__main__":                              # kiểm thử nhanh không cần Arduino
    ang = lambda y, p, r, v=True: {"yaw": y, "pitch": p, "roll": r, "roll_valid": v}
    c = ArduinoController("dry", verbose=False, invert="", noise="off", finger_stable=1)
    t = c.targets([1, 0, 0, 1, 1], ang(0, 0, 0))              # [cái, trỏ, giữa, nhẫn, út]
    assert [t[f"n{i}"] for i in (5, 4, 3, 2, 1)] == [1, 0, 0, 1, 1] and (t["f"], t["r"], t["s"]) == (90, 90, 0), t
    assert c.yaw_value(40) == 170 and c.yaw_value(-40) == 10 and c.pitch_value(-80) == 10 and c.pitch_value(99) == 170
    for roll, exp in [(0, 0), (-90, 650), (-180, 1300), (180, 1300), (170, 1300), (-170, 1228), (20, 0), (100, 1300)]:
        assert c.roll_value(roll) == exp, (roll, c.roll_value(roll), exp)
    assert "s" not in c.targets([0] * 5, ang(0, 0, -90, False))
    c2 = ArduinoController("dry", verbose=False, invert="roll,pitch", noise="off")
    assert c2.roll_value(-90) == 650 and c2.roll_value(0) == 1300 and c2.pitch_value(80) == 10
    # ngón: gửi số ngón chỉ khi ĐỔI trạng thái (sketch đảo trạng thái)
    c = ArduinoController("dry", verbose=False, invert="", min_dt=0.0, finger_dt=0.0, noise="off", finger_stable=1)
    n1 = c.update([0, 0, 0, 0, 0], ang(0, 0, 0)); n2 = c.update([1, 0, 0, 0, 1], ang(0, 0, 0))
    n3 = c.update([1, 0, 0, 0, 1], ang(0, 0, 0)); n4 = c.update([0, 0, 0, 0, 1], ang(10, 0, 0))
    assert n1 == ["f090", "r090", "s0"] and n2 == ["5", "1"] and n3 == [] and n4 == ["5", "r110"], (n1, n2, n3, n4)
    # chống nhiễu ngón: phải ổn định 3 khung
    c = ArduinoController("dry", verbose=False, invert="", min_dt=0.0, finger_dt=0.0, noise="off", finger_stable=3)
    r = [c.update(f, ang(0, 0, 0)) for f in ([1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0])]
    assert [x for x in r[1:3] if "5" in x] == [] and "5" in r[4], r                        # nhấp nháy 1 khung: không đảo; ổn định 3 khung: đảo
    # khung bàn tay: úp giữ nguyên, ngửa đảo dấu, bắt tay đổi vai trò f <-> r
    y, p = world_to_hand(10, 30, 0); assert abs(y - 10) < 1e-9 and abs(p - 30) < 1e-9
    y, p = world_to_hand(10, 30, 180); assert abs(y + 10) < 1e-9 and abs(p + 30) < 1e-9, (y, p)
    y, p = world_to_hand(0, 30, -90); assert abs(y - 30) < 1e-9 and abs(p) < 1e-9, (y, p)
    y, p = world_to_hand(0, 30, 90); assert abs(y + 30) < 1e-9 and abs(p) < 1e-9, (y, p)
    y, p = world_to_hand(25, 0, -90); assert abs(y) < 1e-9 and abs(p + 25) < 1e-9, (y, p)
    import random                                           # khứ hồi: servo (f, r) trong hệ bàn tay -> thế giới (Ry(roll)) -> world_to_hand ra lại (f, r)
    for _ in range(200):
        fl, rl, rol = random.uniform(-80, 80), random.uniform(-40, 40), random.uniform(-180, 180)
        a_, b_ = math.radians(rl), math.radians(fl)
        x, yy, z = math.sin(a_), math.cos(a_) * math.cos(b_), math.cos(a_) * math.sin(b_)
        th = math.radians(rol); xw, zw = math.cos(th) * x + math.sin(th) * z, -math.sin(th) * x + math.cos(th) * z
        yaw_w, pitch_w = math.degrees(math.atan2(xw, math.hypot(yy, zw))), math.degrees(math.atan2(zw, yy))
        r2, f2 = world_to_hand(yaw_w, pitch_w, rol)
        assert abs(r2 - rl) < 1e-6 and abs(f2 - fl) < 1e-6, (fl, rl, rol, f2, r2)
    ch = ArduinoController("dry", verbose=False, invert="", noise="off", min_dt=0.0, finger_stable=1)    # cùng gập lên trời 30 độ: úp và ngửa cho f NGƯỢC nhau
    up = ch.update([0] * 5, ang(0, 30, 0)); dn = ArduinoController("dry", verbose=False, invert="", noise="off", finger_stable=1).update([0] * 5, ang(0, 30, 180))
    assert up[0] == "f" + f"{ch.pitch_value(30):03d}" and dn[0] == "f" + f"{ch.pitch_value(-30):03d}" and up[0] != dn[0], (up, dn)
    assert ArduinoController("dry", verbose=False, invert="", noise="off", hand_frame=False, finger_stable=1).update([0] * 5, ang(0, 30, 180))[0] == up[0]
    # NoiseGuard
    g = NoiseGuard(mode="skip")
    outs = [g.filter(ang(0, p, -90))["pitch"] for p in (0, 1, 2, 3, 70, 3, 4)]            # 70: nhảy 67 > 50 -> bỏ qua
    assert outs == [0, 1, 2, 3, 3, 3, 4], outs
    g = NoiseGuard(mode="skip", relock=6)
    outs = [g.filter(ang(0, p, -90))["pitch"] for p in [0] + [60] * 8]                     # nhảy thật, ổn định -> chấp nhận ở khung thứ 6
    assert outs[:6] == [0] * 6 and outs[6] == 60, outs
    g = NoiseGuard(mode="skip")
    assert g.filter(ang(0, 0, -90))["yaw"] == 0 and all(g.filter(ang(70, 0, -90))["yaw"] == 0 for _ in range(20))   # yaw 70 > 1.5 x 40: không bao giờ chấp nhận
    g = NoiseGuard(mode="center", center_after=10)
    g.filter(ang(0, 20, -90))
    outs = [g.filter(ang(0, p, -90))["pitch"] for p in [75, -75] * 6]                      # nhiễu dao động: giữ cũ rồi về giữa
    assert outs[0] == 20 and outs[8] == 20 and outs[9] == 0 and outs[-1] == 0, outs
    g = NoiseGuard(mode="skip")                                                             # roll vòng ±180
    assert g.filter(ang(0, 0, -179))["roll"] == -179 and g.filter(ang(0, 0, 179))["roll"] == 179
    g = NoiseGuard(mode="skip"); g.filter(ang(0, 0, -90)); assert g.filter(ang(0, 0, 90))["roll"] == -90   # nhảy 180 (nhiễu đổi ngón cái/út): bỏ qua
    # động cơ bước: chờ XONG mới gửi s tiếp
    class FakeSer:
        def __init__(self): self.out, self.inp = [], b""
        in_waiting = property(lambda s: len(s.inp))
        def read(self, n): d, s_ = self.inp[:n], self; s_.inp = s_.inp[n:]; return d
        def write(self, b): self.out.append(b.decode().strip())
        def close(self): pass
    fk = FakeSer(); fk.inp = b"San sang.\nDang ve home...\nHOME\n"
    c = ArduinoController("COMX", serial_obj=fk, verbose=False, invert="", min_dt=0.0, finger_dt=0.0, noise="off", finger_stable=1)
    c.update([0] * 5, ang(0, 0, 0)); assert fk.out == ["f090", "r090", "s0"] and c.s_busy, fk.out
    c.update([0] * 5, ang(0, 0, -90)); assert fk.out[-1] == "s0", fk.out                    # còn bận: chưa gửi s mới
    fk.inp = b"QUAY 0\nXONG ght=0 eht=0\n"
    c.update([0] * 5, ang(0, 0, -90)); assert fk.out[-1] == "s650" and c.s_busy, fk.out    # đã XONG: gửi giá trị mới nhất
    m = len(fk.out); fk.inp = b"BAN\n"; c.update([0] * 5, ang(0, 0, -90)); assert len(fk.out) == m + 1 and fk.out[-1] == "s650" and c.s_busy, fk.out   # BAN: gửi lại
    print("arduino_link: TẤT CẢ ĐẠT")