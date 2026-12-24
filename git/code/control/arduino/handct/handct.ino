// ===========================================================================
//  HAND CONTROL: 5 ngon + 2 servo co tay (qua PCA9685) + dong co buoc quay roll
//                (AccelStepper + DRV8825, encoder, cong tac home)
//
//  Serial 9600 baud, ket thuc dong bang Newline. Cac lenh:
//    1..5   : dao mo <-> dong ngon 1..5 (dong xong 500 ms thi noi long)
//    faaa   : kenh KENH_F quay aaa do (000-180), vi du f090
//    rbbb   : kenh KENH_R quay bbb do (000-180), vi du r045
//    sXXX   : dong co buoc quay den goc XXX do so voi home, vi du s90
//    z      : ve an toan: ngon = 0 (mo), f = 010, r = 010, stepper = s0, xong bao "AN TOAN XONG"
//    h      : heartbeat tu may tinh (im lang). Sau khi nhan 'h' lan dau, mat tin hieu > 3 s thi tu ve an toan
//

//  Chan Arduino Uno:
//    PCA9685 : SDA = A4, SCL = A5 (I2C, dia chi 0x40)
//    Stepper : STEP = D4, DIR = D5, HOME = D8 (cong tac, noi xuong GND), ENCODER = D2
//  (D4, D5 la chan so, khac voi A4, A5, nen khong trung nhau)
// ===========================================================================
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <AccelStepper.h>

// ============================ PCA9685 + SERVO ==============================
Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(0x40);

const int XUNG_MIN_US = 500;    // xung ung voi 0 do
const int XUNG_MAX_US = 2400;   // xung ung voi 180 do
const unsigned long THOI_GIAN_NOI_MS = 500;   // cho 500 ms roi noi long

const int SO_NGON = 5;
const int KENH_F = 15;          // lenh faaa -> kenh 15
const int KENH_R = 16;          // lenh rbbb -> kenh 16

// ---- Trang thai an toan (khi tat chuong trinh / mat ket noi) ----
const int GOC_AN_TOAN_FR = 10;                         // f va r ve 010
const unsigned long THOI_GIAN_MAT_KET_NOI_MS = 3000;   // sau khi da nhan 'h', im lang qua 3 s -> ve an toan
const bool FR_VE_AN_TOAN_KHI_KHOI_DONG = true;         // Uno tu reset khi dong cong COM -> dua f, r ve an toan luc khoi dong

// Chi so mang 0..4 ung voi ngon/kenh 1..5
//                              k1   k2   k3   k4   k5
const int GOC_MO[SO_NGON]    = {160,  20, 160,  20, 160};
const int GOC_DONG[SO_NGON]  = { 30, 150,  30, 150,  30};
const int GOC_NOI[SO_NGON]   = { 40, 140,  40, 140,  40};   // goc noi sau khi dong 500 ms

bool dangDong[SO_NGON]              = {false, false, false, false, false};   // false = dang mo
bool choNoi[SO_NGON]                = {false, false, false, false, false};
unsigned long thoiDiemDong[SO_NGON] = {0, 0, 0, 0, 0};

int gocSangXung(int goc) {
  return map(goc, 0, 180, XUNG_MIN_US, XUNG_MAX_US);
}

// kenh: 1..16 ; doi "kenh - 1" thanh "kenh" neu ban danh so kenh theo 0..15 in tren bo
void datGoc(int kenh, int goc) {
  pwm.writeMicroseconds(kenh - 1, gocSangXung(goc));
}

void daoTrangThai(int a) {
  int i = a - 1;
  if (dangDong[i]) {
    // dang dong -> mo
    datGoc(a, GOC_MO[i]);
    dangDong[i] = false;
    choNoi[i] = false;                 // huy lenh noi long dang cho (neu co)
    Serial.print("Ngon "); Serial.print(a);
    Serial.print(" MO -> goc "); Serial.println(GOC_MO[i]);
  } else {
    // dang mo -> dong
    datGoc(a, GOC_DONG[i]);
    dangDong[i] = true;
    choNoi[i] = true;
    thoiDiemDong[i] = millis();
    Serial.print("Ngon "); Serial.print(a);
    Serial.print(" DONG -> goc "); Serial.println(GOC_DONG[i]);
  }
}

// Lenh dang f/r + 3 chu so goc. phanSo la 3 ky tu sau chu f/r
void xuLyGocTuyDinh(int kenh, const char* phanSo) {
  for (int i = 0; i < 3; i++) {
    if (!isDigit(phanSo[i])) {
      Serial.println("Sai dinh dang. Goc phai la 3 chu so, vi du f090");
      return;
    }
  }
  int goc = atoi(phanSo);
  if (goc < 0 || goc > 180) {
    Serial.println("Goc phai tu 000 den 180");
    return;
  }
  datGoc(kenh, goc);
  Serial.print("Kenh "); Serial.print(kenh);
  Serial.print(" -> goc "); Serial.println(goc);
}

// Goi moi vong loop(): sau 500 ms ke tu luc dong thi noi nhe de servo khong phai giu tai
void capNhatNoiLong() {
  unsigned long now = millis();
  for (int i = 0; i < SO_NGON; i++) {
    if (choNoi[i] && (now - thoiDiemDong[i] >= THOI_GIAN_NOI_MS)) {
      datGoc(i + 1, GOC_NOI[i]);
      choNoi[i] = false;
      Serial.print("Ngon "); Serial.print(i + 1);
      Serial.print(" noi -> goc "); Serial.println(GOC_NOI[i]);
    }
  }
}

// ============================ DONG CO BUOC =================================
// ---------- Chan ----------
const int DIR_PIN     = 5;
const int STEP_PIN    = 4;
const int HOME_PIN    = 8;
const int ENCODER_PIN = 2;

// ---------- Thong so ----------
const long  BUOC_MOI_VONG = 200;      // 200
const long  XUNG_MOI_VONG = 15;     // encoder 15 ranh
const float BUOC_MOI_XUNG = (float)BUOC_MOI_VONG / XUNG_MOI_VONG;

AccelStepper dongCo(AccelStepper::DRIVER, STEP_PIN, DIR_PIN);

// ---------- Bien theo doi ----------
float ght = 0;                       // goc dich hien tai so voi home (do)
volatile long eht = 0;               // so xung encoder (tang khi quay thuan, giam khi nghich)
volatile int8_t huong = 1;           // chieu quay dang chay: +1 thuan, -1 nghich
volatile unsigned long lanCuoi = 0;  // chong nhieu xung
volatile long viTriXung[40];
volatile byte soXung = 0;

long mucTieu = 0;                    // dich tinh bang buoc
bool dangChay = false;
bool canVeHome = false;

// ---------- Kiem tra/bu xung khong chan (thay cho delay) ----------
const byte KT_CHO = 0;               // dang cho truc dung yen
const byte KT_BU  = 1;               // dang chay buoc bu
const unsigned long KT_CHO_YEN_MS = 150;
bool dangKiemTra = false;            // dang trong qua trinh kiem tra/bu sau khi quay tron vong
byte ktBuoc = KT_CHO;
unsigned long ktMoc = 0;             // moc thoi gian bat dau cho
byte ktLanBu = 0;                    // so lan bu da lam
bool ktDaBu = false;

// ---------- Ngat encoder ----------
volatile long viTriCuoi = -1000000;

void demXung() {
  long vt = dongCo.currentPosition();
  if (labs(vt - viTriCuoi) < 9) return;   // xung gia, bo qua
  viTriCuoi = vt;
  eht += huong;
}

// ---------- Ve home ----------
void veHome() {
  huong = -1;
  dongCo.setSpeed(-300);             // quay thuan (doi thanh -1600 neu nguoc)
  while (digitalRead(HOME_PIN) == HIGH) {
    dongCo.runSpeed();
  }
  dongCo.setCurrentPosition(0);
  mucTieu = 0;
  ght = 0;
  noInterrupts(); eht = 0; interrupts();
  Serial.println("HOME");
  viTriCuoi = -1000000;
}

// ---------- In ket qua khi da xong han (sau khi quay, hoac sau khi kiem tra/bu xong) ----------
void baoXong() {
  noInterrupts(); long e = eht; interrupts();
  Serial.print("XONG ght=");
  Serial.print(ght);
  Serial.print(" eht=");
  Serial.println(e);
  for (byte i = 0; i < soXung; i++) {
    Serial.print(viTriXung[i]);
    Serial.print(' ');
  }
  Serial.println();
  soXung = 0;
}

// ---------- Kiem tra khi tron vong, bu neu thieu hoac thua xung (KHONG CHAN) ----------
// Chay xen vao loop(): batDauKiemTra() bat dau, chayKiemTra() goi moi vong loop() cho den khi xong.
// Quy trinh giong ban cu: toi da 5 lan { cho 150 ms -> do lech -> neu lech > 1 xung thi bu }.
void batDauKiemTra() {
  ktLanBu = 0;
  ktDaBu = false;
  ktBuoc = KT_CHO;
  ktMoc = millis();
  dangKiemTra = true;
}

void ketThucKiemTra() {
  if (ktDaBu) {
    dongCo.setCurrentPosition(mucTieu);
    canVeHome = true;                                      // lenh sau se ve home dat lai
  }
  dangKiemTra = false;
  baoXong();
}

void chayKiemTra() {
  if (ktBuoc == KT_CHO) {
    if (millis() - ktMoc < KT_CHO_YEN_MS) return;          // chua het 150 ms, de loop() lam viec khac

    long can = (mucTieu / BUOC_MOI_VONG) * XUNG_MOI_VONG;  // so xung dung ra phai co
    noInterrupts(); long e = eht; interrupts();
    long lech = can - e;                                   // duong = thieu xung
    if (labs(lech) <= 1) {                                 // sai 1 xung thi coi la dat
      ketThucKiemTra();
      return;
    }

    Serial.print("BU ");
    Serial.println(lech);
    ktDaBu = true;
    ktLanBu++;

    long buoc = lround(lech * BUOC_MOI_XUNG);
    huong = (buoc > 0) ? 1 : -1;
    dongCo.move(buoc);                                     // loop() goi dongCo.run() de chay buoc bu
    ktBuoc = KT_BU;
  } else {                                                 // KT_BU
    if (dongCo.distanceToGo() != 0) return;                // buoc bu chua xong
    if (ktLanBu >= 5) {                                    // da bu du 5 lan
      ketThucKiemTra();
    } else {
      ktBuoc = KT_CHO;
      ktMoc = millis();
    }
  }
}

// ---------- Lenh stepper: sXX (b la chuoi bat dau bang 's') ----------
void lenhStepper(const char* b) {
  if (dangChay || dangKiemTra) {
    Serial.println("BAN");
    return;
  }

  float goc = atof(b + 1);
  if (goc < 0) return;
  if (canVeHome) {
    Serial.println("VE HOME");
    veHome();
    canVeHome = false;
  }
  long dich = lround(goc * BUOC_MOI_VONG / 360.0);
  long diff = dich - dongCo.currentPosition();
  if (diff == 0) {
    Serial.println("XONG");
    return;
  }

  ght = goc;
  mucTieu = dich;
  int8_t huongMoi = (diff > 0) ? 1 : -1;
  if (huongMoi != huong) viTriCuoi = -1000000;
  huong = huongMoi;
  dongCo.moveTo(mucTieu);
  dangChay = true;

  Serial.print("QUAY ");
  Serial.println(goc);
}

void chamCongTac() {
  long pos = dongCo.currentPosition();
  long gan = lround((float)pos / BUOC_MOI_VONG) * BUOC_MOI_VONG;   // home gan nhat (0, 360, 720...)

  bool gan_home = labs(pos - gan) <= BUOC_MOI_VONG / 8;      // dang o trong +-45 do quanh home
  bool diNgang = gan_home && ((huong > 0) ? (mucTieu > gan + BUOC_MOI_VONG / 4)
                                          : (mucTieu < gan - BUOC_MOI_VONG / 4));
  if (diNgang) return;

  dongCo.setCurrentPosition(0);          // dung ngay, dat home = 0
  mucTieu = 0;
  ght = 0;
  noInterrupts(); eht = 0; interrupts();
  viTriCuoi = -1000000;
  Serial.println("CHAM HOME");
}

// ============================ AN TOAN / WATCHDOG ===========================
// Lenh 'z' (hoac mat ket noi): ngon -> 0 (mo), f -> 010, r -> 010, stepper -> s0.
// Lenh 'h' (heartbeat) tu may tinh gui moi ~1 s; da nhan 'h' lan dau thi watchdog moi hoat dong,
// nen dung Serial Monitor go tay (khong gui 'h') thi khong bi ngat.
byte anToan = 0;                     // 0 = khong, 1 = cho stepper ranh de ve s0, 2 = dang ve s0
unsigned long lanNhanCuoi = 0;       // lan cuoi nhan duoc ky tu bat ky tu Serial
bool watchdogBat = false;
bool daVeAnToan = false;             // da ve an toan do mat ket noi, cho den khi co du lieu moi

void veAnToan() {
  for (int i = 0; i < SO_NGON; i++) {
    datGoc(i + 1, GOC_MO[i]);        // gui lai ca ngon da mo cung duoc, servo dung nguyen
    dangDong[i] = false;
    choNoi[i] = false;
  }
  datGoc(KENH_F, GOC_AN_TOAN_FR);
  datGoc(KENH_R, GOC_AN_TOAN_FR);
  anToan = 1;                        // stepper ve s0 khi het quay/kiem tra
  Serial.println("AN TOAN: ngon=0, f=010, r=010, step=s0");
}

// Goi moi vong loop() (khong chan)
void capNhatAnToan() {
  if (watchdogBat && !daVeAnToan && anToan == 0 &&
      millis() - lanNhanCuoi > THOI_GIAN_MAT_KET_NOI_MS) {
    daVeAnToan = true;
    Serial.println("MAT KET NOI");
    veAnToan();
  }

  if (anToan == 1 && !dangChay && !dangKiemTra) {
    lenhStepper("s0");
    anToan = 2;
  } else if (anToan == 2 && !dangChay && !dangKiemTra) {
    anToan = 0;
    Serial.println("AN TOAN XONG");
  }
}

// ============================ NHAN LENH SERIAL =============================
char bufLenh[16];
byte doDai = 0;
bool trandBuf = false;               // dong qua dai: bo ca dong

// Phan loai 1 dong lenh da nhan du
void xuLyDong(char* s) {
  while (*s == ' ' || *s == '\t') s++;                 // bo khoang trang dau
  int len = strlen(s);
  while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t')) s[--len] = '\0';   // bo khoang trang cuoi
  if (len == 0) return;

  char dau = s[0];

  // h: heartbeat tu may tinh (im lang, chi bat watchdog va lam moi thoi gian nhan)
  if ((dau == 'h' || dau == 'H') && len == 1) {
    watchdogBat = true;
    return;
  }

  // z: ve trang thai an toan
  if ((dau == 'z' || dau == 'Z') && len == 1) {
    veAnToan();
    return;
  }

  // sXXX: dong co buoc
  if (dau == 's' || dau == 'S') {
    lenhStepper(s);
    return;
  }

  // faaa hoac rbbb (khong phan biet hoa thuong): servo co tay
  if (dau == 'f' || dau == 'F' || dau == 'r' || dau == 'R') {
    if (len != 4) {
      Serial.println("Sai dinh dang. Nhap f hoac r kem 3 chu so, vi du f090");
      return;
    }
    int kenh = (dau == 'f' || dau == 'F') ? KENH_F : KENH_R;
    xuLyGocTuyDinh(kenh, s + 1);
    return;
  }

  // 1..5: dao trang thai ngon
  if (len != 1 || !isDigit(s[0])) {
    Serial.println("Sai dinh dang. Nhap 1-5, hoac faaa, rbbb, sXXX");
    return;
  }
  int a = s[0] - '0';
  if (a < 1 || a > SO_NGON) {
    Serial.println("a phai tu 1 den 5");
    return;
  }
  daoTrangThai(a);
}

// Doc Serial khong chan: gom ky tu cho den Newline
void docSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    lanNhanCuoi = millis();          // co du lieu tu may tinh -> con ket noi
    daVeAnToan = false;
    if (c == '\n' || c == '\r') {
      if (trandBuf) {
        Serial.println("Dong lenh qua dai, bo qua");
        trandBuf = false;
        doDai = 0;
      } else if (doDai > 0) {
        bufLenh[doDai] = '\0';
        xuLyDong(bufLenh);
        doDai = 0;
      }
    } else if (doDai < sizeof(bufLenh) - 1) {
      bufLenh[doDai++] = c;
    } else {
      trandBuf = true;
    }
  }
}

// ================================ SETUP / LOOP =============================
void setup() {
  Serial.begin(9600);

  // ---- PCA9685 + servo ----
  pwm.begin();
  Wire.setClock(400000);                 // I2C 400 kHz: lenh servo ngan hon, it lam cham xung stepper
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);
  delay(10);

  // Dua tat ca ngon ve trang thai MO de khop voi bien nho (lech nhau 200 ms de giam sut ap)
  for (int i = 0; i < SO_NGON; i++) {
    datGoc(i + 1, GOC_MO[i]);
    delay(200);
  }
  // Uno tu reset khi cong COM dong/mo, luc do Arduino khoi dong lai: dua f, r ve goc an toan
  if (FR_VE_AN_TOAN_KHI_KHOI_DONG) {
    datGoc(KENH_F, GOC_AN_TOAN_FR);
    datGoc(KENH_R, GOC_AN_TOAN_FR);
  }

  // ---- Dong co buoc ----
  pinMode(HOME_PIN, INPUT_PULLUP);
  pinMode(ENCODER_PIN, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENCODER_PIN), demXung, FALLING);

  dongCo.setMinPulseWidth(5);
  dongCo.setMaxSpeed(800);
  dongCo.setAcceleration(32000);

  Serial.println("San sang.");
  Serial.println("  a (1-5)  : dao trang thai ngon a (mo <-> dong)");
  Serial.println("  faaa     : kenh 15 xoay aaa do (000-180), vi du f090");
  Serial.println("  rbbb     : kenh 16 xoay bbb do (000-180), vi du r045");
  Serial.println("  sXXX     : stepper quay den goc XXX do so voi home, vi du s90");
  Serial.println("  z        : ve an toan (ngon=0, f=010, r=010, step=s0)");
  Serial.println("  h        : heartbeat (khong phan hoi); mat > 3 s thi tu ve an toan");
  Serial.println("Dang ve home...");

  veHome();
}

void loop() {
  docSerial();
  capNhatNoiLong();                                   // servo: noi long sau 500 ms

  static bool nutCu = false;
  bool nutNay = (digitalRead(HOME_PIN) == LOW);
  if (dangChay && nutNay && !nutCu) chamCongTac();   // chi xet luc vua bat
  nutCu = nutNay;
  dongCo.run();

  if (dangChay && dongCo.distanceToGo() == 0) {
    dangChay = false;

    if (mucTieu % BUOC_MOI_VONG == 0) {      // ght la boi cua 360 thi moi kiem tra
      batDauKiemTra();                       // khong chan: bao XONG sau khi kiem tra xong
    } else {
      baoXong();
    }
  }

  if (dangKiemTra) chayKiemTra();

  capNhatAnToan();                         // watchdog mat ket noi + ve an toan
}