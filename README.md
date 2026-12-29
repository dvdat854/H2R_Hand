# H2R_Hand

Điều khiển bàn tay robot bằng **bàn tay phải của người** qua **hai camera**.

Dự án gồm bốn phần:

1. **Mô hình 2D**: mạng CNN (ResNet + heatmap) tìm 7 điểm trên bàn tay trong từng ảnh: ngón cái, trỏ, giữa, nhẫn, út, tâm lòng bàn tay, cổ tay.
2. **Ghép 3D**: kết hợp 7 điểm 2D của hai camera (một camera bên trái, một camera phía trên) thành toạ độ 3D (cm).
3. **Trạng thái bàn tay**: từ toạ độ 3D tính ra 5 ngón gập hay duỗi (vector nhị phân) và 3 góc cổ tay (yaw, pitch, roll) để gửi cho robot.
4. **Điều khiển robot**: robot ảo mô phỏng cánh tay và chương trình Arduino điều khiển bàn tay robot thật (5 servo ngón, 2 servo cổ tay, 1 động cơ bước xoay cổ tay) qua cổng COM.

Hệ trục toạ độ: **x** sang trái, **y** về phía trước (dọc cẳng tay), **z** lên trên.

---

## 1. Cấu trúc thư mục

```
H2R_Hand/                       <- thư mục gốc của dự án (TÊN PHẢI LÀ H2R_Hand)
├── .vscode/                    cấu hình VS Code
├── .gitignore
├── README.md
├── driver/                     ảnh dữ liệu và mô hình so sánh (KHÔNG có trên Git, tải từ Google Drive; Drive còn có video, hình ảnh và báo cáo dự án)
│   ├── coco_keypoint/          nhãn (file COCO xuất từ CVAT)
│   ├── IMG/                    ảnh huấn luyện
│   └── models/                 mô hình so sánh có sẵn
├── git/                        phần được quản lý trên Git
│   ├── code/                   mã nguồn
│   │   ├── capture/            chụp ảnh từ hai camera
│   │   ├── check/              kiểm tra GPU, xem ảnh tăng cường, rà soát nhãn, quét dự án
│   │   ├── common/             thư viện dùng chung (cấu hình, dữ liệu, mô hình, ghép 3D, trạng thái bàn tay, viewer 3D)
│   │   ├── control/
│   │   │   ├──arduino/        giao tiếp Arduino: arduino_link.py
│   │   │   └──pc/             kết nối giữa máy tính và arduino
 (phía máy tính) và hand_ct/hand_ct.ino (phía Arduino)
│   │   ├── train/              huấn luyện
│   │   ├── test/               đánh giá, so sánh, chạy trực tiếp, ghép 3D, robot ảo (run_3d.py, run_robot_sim.py)
│   │   └── requirements.txt
│   └── data/
│       ├── coco_keypoint/      nhãn (file COCO xuất từ CVAT)
│       ├── exclude.txt         danh sách ảnh hỏng cần loại (nếu có)
│       └── runs/exp1/          mô hình đã huấn luyện sẵn (best.pt) để chạy ngay, không cần train lại
└── local/                      mọi thứ sinh ra trên máy bạn (KHÔNG đưa lên Git): tự tạo
    ├── .venv/                  môi trường Python
    ├── runs/                   kết quả huấn luyện đầy đủ
    └── out/                    kết quả các công cụ phụ (CSV, ảnh, video, ngưỡng ngón tay...)
```

Mã nguồn tự tìm các thư mục trên từ vị trí của chính nó, nên **không cần sửa đường dẫn trong code** miễn là bạn giữ đúng cấu trúc và thư mục gốc tên **`H2R_Hand`**. Dự án có thể đặt ở bất kỳ ổ đĩa hoặc thư mục nào.

---

## 2. Yêu cầu

- Windows 10/11 và **PowerShell**.
- **Python 3.11.9**.
- **Card NVIDIA** có driver mới để huấn luyện. Dự án được phát triển trên RTX 4060. Chạy thử nghiệm với mô hình có sẵn thì không bắt buộc, nhưng file `requirements.txt` đang cài PyTorch bản CUDA 12.8 (xem mục 8 nếu máy bạn không có GPU).
- **Git** để tải dự án.
- Hai webcam (chỉ cần khi chạy 3D trực tiếp hoặc chụp thêm ảnh).
- Chỉ khi điều khiển robot thật (mục 10): bàn tay robot với **Arduino Uno**, Arduino IDE và thư viện Python `pyserial`. Chạy mô phỏng thì không cần.

---

## 3. Cài đặt (làm một lần)

Mở PowerShell, chuyển đến thư mục bạn muốn đặt dự án. Ví dụ `D:\Projects`:

```powershell
cd D:\Projects
git clone https://github.com/dvdat854/H2R_Hand.git H2R_Hand
cd H2R_Hand
```

Chữ `H2R_Hand` ở cuối lệnh `git clone` bắt buộc phải giữ để thư mục có đúng tên.

Tạo thư mục `local` và môi trường Python bên trong nó:

```powershell
mkdir local
python -m venv local\.venv
local\.venv\Scripts\Activate.ps1
```

Nếu PowerShell báo *"running scripts is disabled"*, chạy lệnh sau một lần cho cửa sổ hiện tại rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Cài thư viện:

```powershell
cd git\code
pip install -r requirements.txt
```

Kiểm tra GPU:

```powershell
python check\check_gpu.py
```

Kết quả đúng: thấy tên card NVIDIA và dòng `cuda`.

### Mỗi lần mở cửa sổ PowerShell mới

```powershell
cd <thư-mục-chứa-dự-án>\H2R_Hand
local\.venv\Scripts\Activate.ps1
cd git\code
```

**Mọi lệnh bên dưới đều chạy từ thư mục `H2R_Hand\git\code` với môi trường đã kích hoạt.** Để lệnh ngắn hơn, ta dùng đường dẫn tương đối `..\..\local\runs` (thư mục `local\runs`).

---

## 4. Tải dữ liệu

Dữ liệu huấn luyện không có trên Git (dung lượng lớn). Tải về từ Google Drive: **[H2R_Hand](https://drive.google.com/drive/folders/1Q9wo_NFscPcb9-qM6R7EHiMGw9oI3PpX?usp=sharing)** .

> **Ghi chú.** Ngoài dữ liệu huấn luyện, thư mục Google Drive còn chứa **video demo, hình ảnh minh hoạ và báo cáo (đồ án tốt nghiệp)** của dự án. Các tệp này chỉ để xem và tham khảo, **không cần** cho việc chạy code; bạn có thể bỏ qua khi giải nén vào `driver\`.

Giải nén sao cho tệp chính là **`H2R_Hand\driver\`**. Trong tệp **`H2R_Hand\driver\IMG\`**, tên ảnh có tiền tố `cam0` (camera bên trái) và `cam1` (camera phía trên).

Kiểm tra đường dẫn đã đúng chưa:

```powershell
python common\config.py
```

Lệnh in ra toàn bộ cấu hình. Hãy xem `json_path` (nhãn), `img_dir` (ảnh), `runs_dir` (kết quả) có trỏ vào đúng thư mục của bạn không.

---

## 5. Chạy nhanh với mô hình có sẵn (không cần train)

Mô hình đã huấn luyện nằm ở `git\data\runs\exp1\best.pt`.

**Xem mô hình dự đoán trên webcam** (nhấn `q` để thoát, `f` đổi bộ lọc làm mượt):

```powershell
python test\predict_live.py --ckpt ..\data\runs\exp1\best.pt
```

Phần ghép 3D xem ở **mục 9**.

---

## 6. Huấn luyện và đánh giá

### Bước 1. Kiểm tra dữ liệu bằng mắt

```powershell
python check\view_augment.py
```

Dùng nút Trước/Sau để duyệt ảnh, nhấn `r` để tạo biến thể mới. Nếu thấy nhãn lệch khỏi bàn tay, ghi lại để sửa trong CVAT.

### Bước 2. Chạy thử nhanh (vài phút)

```powershell
python train\train.py --name thu --set debug_n=64 epochs=2 workers=0
```

Chạy hết không lỗi là môi trường ổn. Có thể xoá thư mục `local\runs\thu`.

### Bước 3. Huấn luyện thật

```powershell
python train\train.py --name exp2 --set epochs=80 patience=40
```

- `exp2` là tên lần chạy, đặt tuỳ ý. Kết quả lưu ở `local\runs\exp2\`.
- Cuối quá trình in điểm trên tập val và test.
- Bị dừng giữa chừng thì thêm `--resume` để chạy tiếp.
- Mọi tham số (số epoch, kích thước ảnh, backbone...) nằm trong `common\config.py`, hoặc đổi nhanh bằng `--set tên=giá_trị`.
- Khi train xong, bản gọn (`best.pt` nửa độ chính xác cùng vài file nhỏ) có thể được chép sang `git\data\runs\<tên>\` (cấu hình `deploy_dir`).

### Bước 4. Đánh giá trên tập test

```powershell
python test\evaluate.py --run ..\..\local\runs\exp2 --split test --bench
```

Kết quả nằm trong `local\runs\exp2\`: `report_test.txt`, `errors_test.csv`, thư mục `eval_test\`. Xem bảng "Đạt/chưa đạt" và bảng lọc theo độ tin cậy.

### Bước 5. Rà soát nhãn nghi sai

```powershell
python check\audit_labels.py --run ..\..\local\runs\exp2
```

Mở `local\runs\exp2\audit\index.html` bằng trình duyệt. Sửa nhãn trong CVAT, tải lại file COCO vào `git\data\coco_keypoint\`, rồi quay lại bước 3.

---

## 7. So sánh với mô hình có sẵn (tuỳ chọn)

Cần tải mô hình MediaPipe `hand_landmarker.task` tại Google Driver và đặt vào `driver\models\`.

```powershell
python test\compare_images.py --run ..\..\local\runs\exp2 --split test --no_openpose --mediapipe
```

Kết quả ở `local\runs\exp2\compare_test\`.

So sánh trên video hoặc webcam:

```powershell
python test\compare_video.py --ckpt ..\..\local\runs\exp2\best.pt --video clip.mp4 --no_openpose --mediapipe
python test\compare_video.py --ckpt ..\..\local\runs\exp2\best.pt --cam 0 --show --no_openpose --mediapipe
```

Kết quả ở `local\out\`: `so_sanh.mp4`, `_report.txt`, `_frames.csv`.

Muốn so sánh cả OpenPose của OpenCV: cài `opencv-python==4.10.0.84`, tải hai file mô hình OpenPose vào `models\`, rồi chạy với `--op_crop both --mediapipe` (bỏ `--no_openpose`).

---

## 8. Chụp thêm dữ liệu và các tiện ích khác

**Chụp ảnh từ hai camera:**

```powershell
python capture\dual_cam_capture.py
```

Sau khi chụp, gắn nhãn 7 điểm trong CVAT, xuất COCO vào `git\data\coco_keypoint\` và huấn luyện lại.

**Quét dự án** (liệt kê code, tập tin, video, ảnh để quyết định đưa gì lên Git hoặc Drive):

```powershell
python check\scan_project.py
```

**Xuất bản gọn để đưa lên Git:**

```powershell
python common\export_deploy.py --run ..\..\local\runs\exp2 --dest ..\data\runs\exp2 --fp16
```

---

## 9. Ghép 3D, trạng thái 5 ngón và góc cổ tay

### Bố trí camera

- Dùng **bàn tay phải**, cẳng tay cố định và song song với trục y.
- **cam0** ở phía **bên trái** bàn tay, **cam1** ở phía **trên**, cách bàn tay khoảng **50 cm**, hai trục quang học xấp xỉ vuông góc.
- Nếu bố trí của bạn khác (đổi chỗ camera, quay ảnh...), xem mục "Hiệu chuẩn" bên dưới.

### Hiệu chuẩn (làm khi đổi camera hoặc đổi vị trí)

**1. Tìm hệ số cm/pixel cho từng camera.** Đo chiều dài thật **từ nếp cổ tay đến đầu ngón giữa khi duỗi thẳng** (ví dụ 18.5 cm), rồi chạy:

```powershell
python test\run_3d.py --source model --ckpt ..\data\runs\exp1\best.pt --frames all --calib_len 18.5
```

Lệnh in ra hai giá trị `--scale_top` và `--scale_side`. **Mọi lệnh bên dưới dùng hai giá trị của bạn**, không dùng số trong ví dụ. Ví dụ dưới đây là của tác giả:

```
--scale_top 0.0302 --scale_side 0.0317
```

**2. Kiểm tra trục.** Mặc định `--top_axes x-,y-` và `--side_axes z-,y+` đúng với bố trí của tác giả. Với bố trí khác, thử tự động các cách gán:

```powershell
python test\run_3d.py --source labels --search_axes
```

Chọn dòng có điểm nhỏ nhất. Dấu của x và z vẫn phải kiểm tra bằng cách di chuyển tay thật.

**3. Chạy ghép 3D và xem độ khớp:**

```powershell
python test\run_3d.py --source model --ckpt ..\data\runs\exp1\best.pt --frames 100-140 --y_offset auto --scale_top 0.0302 --scale_side 0.0317 --plot
```

Chỉ số cần nhìn: **phần dư |y_trên − y_bên|**. Trung vị dưới 1 cm và tỉ lệ hợp lệ trên 90% là tốt. Dòng "Độ lệch gốc y tự ước lượng" cho giá trị để dùng với `--y_offset`.

**4. Tính ngưỡng gập/duỗi từng ngón từ dữ liệu:**

```powershell
python test\run_3d.py --source model --ckpt ..\data\runs\exp1\best.pt --frames all --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317 --calib_thr
```

Kết quả lưu ở `local\out\finger_thr.json`. Ngón cái thường tách kém hơn bốn ngón còn lại; nếu thấy ngón cái báo sai, mở file JSON và sửa tay `thr` và `margin` của `thumb`. **Chạy lại `--calib_thr` sẽ ghi đè file này.**

### Chạy

**Trên ảnh trong dữ liệu:**

```powershell
python test\run_3d.py --source model --ckpt ..\data\runs\exp1\best.pt --frames 100-140 --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317 --state
```

Xuất `local\out\pose3d.csv` (toạ độ 7 điểm) và `local\out\state3d.csv` (khoảng cách ngón, vector 5 ngón, góc cổ tay).

**Trực tiếp từ hai webcam:**

```powershell
python test\run_3d.py --source live --ckpt ..\data\runs\exp1\best.pt --cam_side 0 --cam_top 1 --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317 --state --print_hz 5
```

Nhấn `q` hoặc `ESC` để thoát. Nếu hai camera bị đổi vị trí, hoán đổi `--cam_side` và `--cam_top`.

### Đọc kết quả

Mỗi dòng in ra có dạng:

```
ngón 01100 | yaw 3 pitch -8 roll -90* | th x,y,z | in x,y,z | ... | wr x,y,z
```

| Phần | Ý nghĩa |
|---|---|
| `ngón 01100` | 5 chữ số theo thứ tự cái, trỏ, giữa, nhẫn, út. **1 = gập, 0 = duỗi** |
| `yaw` | lệch trái/phải của cổ tay (độ). Dương = lệch sang trái |
| `pitch` | gập/ngửa cổ tay (độ). Dương = bàn tay ngẩng lên |
| `roll` | xoay cẳng tay (độ). 0 = lòng bàn tay úp, ±180 = ngửa, −90 = tư thế bắt tay (ngón cái hướng lên) |
| dấu `*` sau roll | roll không tin cậy ở khung này nên **đang giữ giá trị cũ** (ví dụ khi nắm tay hoặc khi điểm ngón cái/út đo kém) |
| `th in mi ri pi pa wr` | toạ độ x,y,z (cm) của ngón cái, trỏ, giữa, nhẫn, út, tâm lòng bàn tay, cổ tay |

---

### Cửa sổ 3D (xem skeleton 7 điểm)

Thêm `--view3d` vào lệnh chạy trực tiếp để mở thêm một cửa sổ **3D skeleton**: 7 điểm trong không gian (cm), nối cổ tay – lòng bàn tay – 5 đầu ngón, kèm 5 ô trạng thái ngón và ba góc cổ tay.

```powershell
python test\run_3d.py --source live --ckpt ..\data\runs\exp1\best.pt --cam_side 0 --cam_top 1 --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317 --state --view3d
```

Cách đọc cửa sổ:

- **Chấm đặc** là điểm khớp giữa hai camera. **Vòng đỏ rỗng** là điểm không khớp (phần dư y vượt `--thr`), nên kém tin cậy.
- Chấm càng to và nét càng dày thì càng gần người xem.
- **Ô đặc** ở góc trên trái là ngón đang **gập**, ô rỗng là ngón duỗi (thứ tự T, I, M, R, P = cái, trỏ, giữa, nhẫn, út).
- Dòng `yaw ... pitch ... roll ...` là ba góc cổ tay. Dấu `*` sau roll nghĩa là đang giữ giá trị cũ.

Điều khiển (bấm khi cửa sổ 3D hoặc cửa sổ camera đang được chọn):

| Phím / chuột | Tác dụng |
|---|---|
| `←` `→` hoặc `A` `D` | Xoay góc nhìn sang trái / phải |
| `↑` `↓` hoặc `W` `S` | Xoay lên / xuống |
| Kéo chuột trái | Xoay tự do |
| `+` `-` hoặc cuộn chuột | Phóng to / thu nhỏ |
| `R` | Về góc nhìn mặc định |
| `V` | Ẩn / hiện cửa sổ 3D |
| `q` hoặc `ESC` | Thoát |

---

### Duyệt ảnh trong dữ liệu bằng nhãn có sẵn (không cần mô hình, không cần camera)

Chế độ `--browse` lấy **nhãn COCO** của từng cặp ảnh `cam0` / `cam1` trong dữ liệu, ghép thành 3D rồi hiện lên cửa sổ 3D. Vì không chạy mô hình nên mọi sai lệch đều do **công thức** (hiệu chuẩn, ghép 3D, ngưỡng ngón, góc cổ tay), rất thuận tiện để kiểm chứng.

```powershell
python test\run_3d.py --browse --frames all --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317
```

Cần có file ngưỡng `local\out\finger_thr.json` (bước 4 ở mục hiệu chuẩn). Nếu chưa có, chương trình dùng ngưỡng mặc định và trạng thái ngón chỉ mang tính tham khảo.

`--frames` nhận `all`, một khoảng như `100-140`, hoặc danh sách như `5,9,12`.

| Phím | Tác dụng |
|---|---|
| `n` `]` `.` `PageDown` | Cặp ảnh **sau** |
| `b` `[` `,` `PageUp` | Cặp ảnh **trước** |
| `N` `B` (chữ hoa) | Nhảy 10 cặp |
| `Home` / `End` | Về đầu / cuối |
| `Space` | Tự chạy (tốc độ `--fps`, mặc định 5 cặp/giây) |
| `←` `→` `↑` `↓`, `A` `D` `W` `S`, kéo chuột | Xoay cửa sổ 3D |
| `+` `-` | Phóng to / thu nhỏ |
| `R` | Đặt lại góc nhìn |
| `V` | Ẩn / hiện cửa sổ 3D |
| `q` hoặc `ESC` | Thoát |

Mỗi cặp ảnh được tính **độc lập** (không nhớ khung trước), nên góc roll của cặp này không bị ảnh hưởng bởi cặp trước.

---

### Cánh tay robot ảo

`run_robot_sim.py` mô phỏng một cánh tay robot **chỉ dùng đúng dữ liệu sẽ gửi cho robot thật**: 5 bit gập/duỗi của ngón và ba góc cổ tay (yaw, pitch, roll). Không dùng toạ độ các điểm. Cánh tay ảo có kích thước xấp xỉ tay người (cẳng tay khoảng 28 cm, cổ tay đến đầu ngón giữa khoảng 18 cm). Cửa sổ hiển thị **hai camera** (kèm điểm 2D) và cánh tay ảo.

**Điều kiện:** đã có `local\out\finger_thr.json` (bước 4 ở mục hiệu chuẩn).

**1. Trực tiếp từ hai webcam:**

```powershell
python test\run_robot_sim.py --ckpt ..\data\runs\exp1\best.pt --cam_side 0 --cam_top 1 --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317
```

**2. Duyệt cặp ảnh trong dữ liệu bằng nhãn (không cần mô hình, không cần camera):**

```powershell
python test\run_robot_sim.py --browse --frames all --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317
```

Phím giống chế độ `--browse` của `run_3d.py` ở trên (`n`/`b` đổi cặp, `Space` tự chạy, xoay góc nhìn).

**3. Phát lại từ file CSV (không cần camera):**

```powershell
python test\run_robot_sim.py --replay ..\..\local\out\state3d.csv
```

File `state3d.csv` do `run_3d.py --state` tạo ra; cũng phát lại được `robot_cmd.csv`. Nhấn `P` để tạm dừng, `--fps` đổi tốc độ.

**Dữ liệu điều khiển xuất ra** (mỗi khung): `thumb index middle ring pinky` (0 hoặc 1, 1 = gập) và `yaw pitch roll` (độ).

- Luôn ghi vào `local\out\robot_cmd.csv` (đổi bằng `--out`).
- Gửi xuống Arduino qua cổng COM khi thêm `--com COMx`: xem **mục 10**.
- Gửi qua mạng khi thêm `--udp 127.0.0.1:9000`. Mỗi khung là một gói JSON:

  ```json
  {"fingers": [0, 1, 1, 0, 0], "yaw": 3.2, "pitch": -8.0, "roll": -90.0}
  ```

**Giới hạn góc.** Góc được cắt theo tầm vận động cổ tay người: yaw ±40°, pitch ±80° (roll không giới hạn). Số xuất ra là số **đã giới hạn**. Đổi bằng `--lim_yaw`, `--lim_pitch`, hoặc tắt hẳn bằng `--no_limit`. Các giá trị này là chọn của tác giả, hãy chỉnh theo robot thật.

Điều khiển cửa sổ robot: `← → ↑ ↓` (hoặc `A D W S`) hoặc kéo chuột để xoay, `+` `-` phóng to / thu nhỏ, `R` đặt lại, `V` ẩn / hiện, `q` hoặc `ESC` thoát.

Các tham số hiệu chuẩn camera (`--scale_top`, `--scale_side`, `--y_offset`, `--top_axes`, `--side_axes`, `--thr`) **giống hệt** `run_3d.py`; hãy dùng đúng giá trị bạn đã hiệu chuẩn ở trên.

---

## 10. Điều khiển bàn tay robot thật qua Arduino

Phần này nối đầu ra của mục 9 (5 bit ngón và ba góc cổ tay) với bàn tay robot tám bậc tự do. Chương trình trên máy tính (`run_robot_sim.py`, thêm `--com`) gửi lệnh văn bản qua cổng COM; chương trình trên Arduino (`hand_ct.ino`) thực thi. Có thể chạy thử toàn bộ phần máy tính mà **không cần Arduino** bằng `--com dry` (chỉ in lệnh ra màn hình).

### Phần cứng

| Thành phần | Số lượng | Vai trò |
|---|---|---|
| Arduino Uno | 1 | Vi điều khiển, nhận lệnh qua USB (UART) |
| PCA9685 (I²C, địa chỉ 0x40) | 1 | Tạo xung PWM cho các servo |
| Servo MG90S | 5 | Gập/duỗi 5 ngón (kênh 1 – 5) |
| Servo MG996R | 2 | Gập cổ tay lên/xuống (kênh 15, lệnh `f`) và trái/phải (kênh 16, lệnh `r`) |
| Động cơ bước 42×42×35 + DRV8825 | 1 | Xoay cẳng tay (lật úp/ngửa, lệnh `s`) |
| Công tắc home, encoder | 1 + 1 | Về gốc và kiểm tra mất bước của động cơ bước |
| Nguồn 12 V, mạch hạ áp LM2596 và XL4015 | | Cấp nguồn cho Arduino, servo và động cơ bước |

Đấu nối chân (Arduino Uno):

| Thiết bị | Chân |
|---|---|
| PCA9685 | SDA = A4, SCL = A5 |
| DRV8825 | STEP = D4, DIR = D5 |
| Công tắc home | D8 (nối xuống GND, dùng điện trở kéo lên nội) |
| Encoder | D2 (ngắt cạnh xuống) |

Nguồn servo **phải tách khỏi nguồn Arduino** và **nối chung GND** với Arduino và PCA9685. Chi tiết sơ đồ điện và bảng linh kiện nằm trong báo cáo đồ án.

### Nạp chương trình cho Arduino

1. Cài Arduino IDE. Trong *Library Manager* cài hai thư viện: **Adafruit PWM Servo Driver Library** và **AccelStepper**.
2. Mở `git\code\control\arduino\hand_ct\hand_ct.ino` (Arduino IDE yêu cầu thư mục sketch trùng tên với file `.ino`).
3. Chọn *Board: Arduino Uno* và đúng cổng COM, rồi nạp.
4. Mở *Serial Monitor*, đặt **9600 baud** và **Newline**. Khi khởi động bo tự về home và in `HOME`; sau đó gõ thử:

| Gõ | Kết quả |
|---|---|
| `1` … `5` | Đảo mở/đóng ngón 1 … 5 (1 = út, 5 = cái) |
| `f090`, `r090` | Hai servo cổ tay về giữa (000 – 180 độ) |
| `s650` | Động cơ bước quay đến 650° so với home |

**Đóng Serial Monitor trước khi chạy chương trình Python**, vì một cổng chỉ một chương trình mở được.

### Giao thức lệnh

Mỗi lệnh kết thúc bằng xuống dòng và điều khiển đúng một động cơ (9600 baud).

| Lệnh | Ý nghĩa | Phạm vi |
|---|---|---|
| `1` … `5` | **Đảo** trạng thái ngón (mở ↔ đóng); 1 = út … 5 = cái | |
| `fbbb` | Gập cổ tay lên/xuống | bbb = 010 … 170 |
| `rccc` | Gập cổ tay trái/phải | ccc = 010 … 170 |
| `sXXXX` | Quay cổ tay đến góc XXXX (độ động cơ bước) | 0 … 1300; `s0` = lòng bàn tay úp, `s1300` = ngửa |
| `z` | Về trạng thái an toàn: mở hết ngón, `f010`, `r010`, `s0` (in `AN TOAN XONG` khi xong) | |
| `h` | Heartbeat (không phản hồi). Sau lần nhận `h` đầu tiên, nếu mất tín hiệu hơn 3 giây thì Arduino tự về an toàn | |

Khi khởi động, sketch đưa các ngón về mở, `f` và `r` về `010` (hằng `GOC_AN_TOAN_FR`), rồi về home. Chương trình Python hiện **chưa gửi heartbeat `h`** nên bộ giám sát mất kết nối chưa bật; muốn dùng, gửi `h` định kỳ khoảng 1 giây một lần. Trong Serial Monitor, gõ `z` để đưa robot về an toàn bất cứ lúc nào.

Vì lệnh ngón chỉ **đảo** trạng thái, chương trình Python tự nhớ trạng thái từng ngón (sau khi Arduino khởi động tất cả ngón đều mở) và chỉ gửi số ngón khi cần đổi. Chương trình Arduino bỏ qua lệnh `s` khi động cơ bước đang chạy (trả `BAN`), nên Python chỉ gửi `s` mới sau khi nhận `XONG` của lệnh trước.

### Chạy

Chạy từ `git\code`, môi trường ảo đã bật. Cần cài thêm thư viện cổng nối tiếp một lần: `pip install pyserial`.

**Thử không cần Arduino (chỉ in lệnh):**

```powershell
python test\run_robot_sim.py --ckpt ..\data\runs\exp1\best.pt --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317 --com dry
```

**Thử không cần camera và mô hình (nhãn có sẵn), kèm cửa sổ skeleton 3D:**

```powershell
python test\run_robot_sim.py --browse --frames all --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317 --com dry --view3d
```

**Điều khiển robot thật:**

```powershell
python test\run_robot_sim.py --ckpt ..\data\runs\exp1\best.pt --y_offset -0.40 --scale_top 0.0302 --scale_side 0.0317 --com COM5 --baud 9600 --com_noise center
```

Thay `COM5` bằng cổng của bạn (Device Manager, mục *Ports*, hoặc lệnh `python -m serial.tools.list_ports`). Mở cổng làm Arduino tự reset và về home; chương trình chờ dòng `HOME` (tối đa 30 giây) rồi mới gửi lệnh. Nếu thứ tự hai camera bị đảo, thêm `--cam_side 1 --cam_top 0`.

> **An toàn.** Lần đầu hãy chạy khi **chưa gắn tải** (hoặc chưa gắn bàn tay) và kiểm tra bằng `--com dry`. Giữ tay gần nguồn để ngắt khi robot chạy sai chiều.

### Quy đổi tham số điều khiển thành lệnh

| Lệnh | Cách tính (giá trị đã kẹp trong tầm vận động) |
|---|---|
| `fbbb` | pitch ±80° → 010 … 170, giữa là `f090` (mặc định **đã đảo chiều**, xem `--com_invert`) |
| `rccc` | yaw ±40° → 010 … 170, giữa là `r090` |
| `sXXXX` | úp (roll 0°) → `s0`; bắt tay (roll −90°) → `s650`; ngửa (roll ±180°) → `s1300` |

**Hai servo cổ tay quay theo roll.** Góc pitch và yaw đo được nằm trong hệ toạ độ cố định, nhưng hai servo gắn sau động cơ quay cổ tay nên chúng gập theo hệ của bàn tay đang quay. Vì vậy chương trình quy đổi sang hệ bàn tay trước khi tính `f` và `r` (`--com_frame hand`, mặc định). Cùng động tác "gập lên trời":

| Tư thế | Gập lên trời 30° cho `f` | Ý nghĩa |
|---|---|---|
| Úp (roll 0°) | `f060` | Gập về phía mu bàn tay |
| Bắt tay (roll −90°) | `f090`, `r` thay đổi | Gập lên trời thành gập trái/phải của cổ tay |
| Ngửa (roll ±180°) | `f120` | Số đo ngược hẳn so với khi úp |

(Số `f` ở bảng tính với chiều đảo mặc định; đổi chiều thì các số đảo lại.) Muốn dùng thẳng pitch và yaw thế giới như bản trước thì thêm `--com_frame world`.

### Đảo chiều servo

Không cần sửa code. Thêm `--com_invert` với tên động cơ cần đảo (tên là `pitch` = servo `f`, `yaw` = servo `r`, `roll` = động cơ bước `s`), cách nhau bằng dấu phẩy:

```powershell
--com_invert pitch,yaw
```

Lưu ý `--com_invert` **thay thế hoàn toàn** giá trị mặc định (`pitch`): muốn đảo cả `f` và `r` phải ghi `pitch,yaw`. Muốn không đảo gì: `--com_invert none`. Giá trị mặc định nằm ở tham số `invert` của `ArduinoController` trong `control\arduino\arduino_link.py` và mặc định của `--com_invert` trong `test\run_robot_sim.py`.

### Chống nhiễu

Nhiễu của mô hình 2D (ví dụ nhầm ngón cái và ngón út làm roll nhảy 180°) có thể làm robot giật hoặc đảo chiều, nên góc thô được lọc trước khi quy đổi:

- Mẫu có pitch/yaw ngoài 1.5 lần tầm vận động, hoặc **nhảy quá** `--com_jump` độ (mặc định 50°; roll 120°) so với khung trước, bị **bỏ qua** (giữ lệnh cũ).
- Nếu sau cú nhảy lớn, `--com_relock` khung liên tiếp (mặc định 6) ổn định quanh giá trị mới thì coi là chuyển động thật và chấp nhận.
- `--com_noise center`: nhiễu kéo dài `--com_center_after` khung (mặc định 10) thì robot **chạy về giữa** (`f090`, `r090`, `s650`) cho đến khi tín hiệu tốt trở lại. Mặc định `skip` chỉ bỏ qua mẫu xấu; `off` tắt bộ lọc.
- Trạng thái ngón phải ổn định `--com_finger_stable` khung (mặc định 3) mới gửi, tránh đảo nhầm ngón vì nhiễu.
- Chỉ gửi khi giá trị đổi (vùng chết `--com_dz` = 2 độ cho `f`, `r`; `--com_dz_s` = 14 đơn vị cho `s`; tối thiểu `--com_min_dt` = 0.05 giây giữa hai lệnh cùng một động cơ). Khi roll không tin cậy (dấu `*`) thì giữ nguyên lệnh `s`.

Các ngưỡng này là giá trị chọn ban đầu; nếu robot phản ứng chậm khi xoay tay nhanh, giảm `--com_relock` hoặc tăng `--com_jump`.

### Hiệu chỉnh cơ khí (trong sketch `hand_ct.ino`)

| Cần chỉnh | Đổi ở |
|---|---|
| Góc mở, đóng và nới lỏng của từng ngón | Mảng `GOC_MO`, `GOC_DONG`, `GOC_NOI` |
| Độ rộng xung ứng với 0° và 180° của servo | `XUNG_MIN_US`, `XUNG_MAX_US` (500 và 2400 µs) |
| Kênh PCA9685 của hai servo cổ tay | `KENH_F` (15), `KENH_R` (16) (hàm `datGoc` trừ 1: sửa nếu bo đánh số kênh từ 0) |
| Góc an toàn của `f`, `r` | `GOC_AN_TOAN_FR` (10) |
| Số bước mỗi vòng, số xung encoder mỗi vòng | `BUOC_MOI_VONG` (200), `XUNG_MOI_VONG` (15). Phải khớp chế độ vi bước của DRV8825 và encoder thực tế |
| Tốc độ, gia tốc động cơ bước | `setMaxSpeed(800)`, `setAcceleration(32000)` |
| Chiều quay về home | Dấu của `setSpeed(-300)` trong `veHome()` |
| Hệ số quy đổi quay cổ tay (1300 độ động cơ ứng với 180° bàn tay, tức tỉ số truyền khoảng 7.2) | `wrist_max` trong `ArduinoController` (hằng `WRIST_MAX` ở đầu `arduino_link.py`) |

Sau khi đổi sketch, nạp lại cho Arduino; sau khi đổi `arduino_link.py`, tự kiểm thử bằng `python control\arduino\arduino_link.py` (in "TẤT CẢ ĐẠT").

---

## 11. Giới hạn đã biết

- Mô hình 2D hay nhầm ngón cái với ngón út khi bàn tay dựng đứng (camera trên nhìn dọc theo ngón tay). Khi đó roll không đáng tin.
- Hệ số cm/pixel là cố định (mô hình trực giao), nên đúng nhất khi tay ở khoảng 50 cm và không dịch chuyển nhiều theo chiều sâu.
- Yaw và pitch tính từ vector cổ tay – lòng bàn tay (khoảng 5 cm) nên nhạy với sai số; thường nhỏ hơn góc thật.
- Ngưỡng ngón tay và hệ số hiệu chuẩn phụ thuộc vào bàn tay và cách đặt camera. Mỗi người dùng nên hiệu chuẩn lại.
- Cánh tay ảo chỉ nhận **5 bit ngón và 3 góc**. Nếu `roll` đang giữ giá trị cũ (dấu `*`) thì robot ảo cũng giữ nguyên góc đó.
- Giới hạn yaw ±40° / pitch ±80° là giá trị ước lượng theo tầm vận động cổ tay người, chưa gắn với một robot cụ thể.
- Hai servo cổ tay phụ thuộc vào roll (mục 10), nên khi roll sai (ví dụ nhầm ngón cái và ngón út) thì `f`, `r` cũng sai theo; bộ chống nhiễu giảm nhưng không loại hết lỗi này.
- Robot ảo dựng hình theo độ lệch trục cố định, còn robot thật có hai servo gắn sau cơ cấu roll; hai mô hình trùng nhau khi roll bằng 0.
- Các ngưỡng chống nhiễu và chiều quay servo là giá trị chọn ban đầu, cần chỉnh khi thử trên robot thật. Động cơ bước đi hết hành trình 1300° mất khoảng 0.9 giây (tính lý thuyết) nên độ trễ roll lớn hơn các khớp khác.

---

## 12. Gỡ lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `Could not find a version that satisfies the requirement torch==...+cu128` | Dòng `--extra-index-url https://download.pytorch.org/whl/cu128` phải nằm ở **đầu** `requirements.txt` |
| `ModuleNotFoundError: No module named 'config'` | Chạy lệnh từ `git\code` (không phải từ thư mục con) và dùng đúng đường dẫn `python train\train.py` |
| Không tìm thấy ảnh/nhãn | Chạy `python common\config.py`, xem `img_dir`, `json_path`. Thư mục gốc phải tên `H2R_Hand`, ảnh phải ở `driver\IMG` |
| `import cv2` rất chậm hoặc bị treo | Gỡ các gói OpenCV trùng lặp (`pip uninstall opencv-python opencv-contrib-python opencv-python-headless`), cài lại đúng một gói. Thêm thư mục dự án vào danh sách loại trừ của Windows Defender |
| Lỗi `readNetFromCaffe` | Phiên bản OpenCV 5.x không có. Cài `opencv-python==4.10.0.84` hoặc chạy với `--no_openpose --mediapipe` |
| MediaPipe thiếu `solutions` hoặc thiếu mô hình | Đặt `hand_landmarker.task` vào `git\code\models\`, hoặc cài `mediapipe==0.10.14` |
| VS Code báo vàng `Import "config" could not be resolved` | Đặt `.vscode\settings.json` ở thư mục gốc `H2R_Hand` với `python.analysis.extraPaths` trỏ vào `git/code/common` |
| Hai webcam không mở được hoặc bị đổi chỗ | Hoán đổi `--cam_side` và `--cam_top`, thử chỉ số khác (0, 1, 2) |
| Chạy trên máy không có GPU | Sửa `requirements.txt`: bỏ dòng `--extra-index-url` và bản `+cu128` của `torch`/`torchvision`, cài bản CPU; huấn luyện sẽ rất chậm |
| Cửa sổ 3D không hiện | Thêm `--view3d` (chỉ áp dụng cho `--source live`). Nếu đã bấm `V` thì bấm `V` lần nữa để hiện lại |
| Phím mũi tên không xoay | Bấm chuột vào cửa sổ 3D hoặc cửa sổ camera trước. Dùng `A D W S` thay thế |
| Chữ trong cửa sổ không có dấu | Bình thường: OpenCV không vẽ được tiếng Việt nên nhãn viết không dấu |
| `--browse` báo không có ngưỡng ngón | Chạy `--calib_thr` (mục 9, bước 4) để tạo `finger_thr.json` |
| Robot sim live không chạy | Kiểm tra đã có `finger_thr.json` và `--ckpt` trỏ đúng `best.pt` |
| Arduino về home nhưng sau đó không điều khiển được | Sai tốc độ baud: đặt `--baud 9600` (khớp `Serial.begin(9600)`). Việc về home do Arduino tự reset khi mở cổng, không chứng tỏ giao tiếp đúng |
| `Không mở được cổng COMx` | Đóng Serial Monitor của Arduino IDE và mọi chương trình đang giữ cổng; kiểm tra lại số cổng trong Device Manager |
| Thiếu thư viện pyserial | `pip install pyserial` |
| Chờ 30 giây rồi in cảnh báo chưa thấy dòng `HOME` | Kiểm tra công tắc home (nối D8 và GND), baud và đã nạp đúng sketch; chương trình vẫn chạy tiếp sau cảnh báo |
| Động cơ bước không nhận lệnh `s` mới | Sketch bỏ qua `s` khi động cơ đang chạy (trả `BAN`); chương trình tự chờ `XONG` rồi gửi giá trị mới nhất, không cần xử lý thêm |
| Ngón tay đảo ngược so với tay thật sau một lúc | Do lệnh ngón chỉ đảo trạng thái nên có thể lệch nếu bạn gõ tay vào Serial Monitor hoặc Arduino tự reset giữa chừng: tắt chương trình và chạy lại để đồng bộ |
| `f` hoặc `r` quay sai chiều | Thêm `--com_invert` (mục 10); nhớ ghi đủ các động cơ cần đảo, ví dụ `pitch,yaw` |
| VS Code báo `Import "arduino_link" could not be resolved` | Chỉ là cảnh báo của trình soạn thảo; thêm `git/code/control/arduino` vào `python.analysis.extraPaths` trong `.vscode\settings.json` |

---

## 13. Tác giả

**Đào Văn Đạt**

*Sinh viên - 64KTRB - Trường Đại học Thủy lợi*

***Năm thực hiện: 2026***

----------

**m/z:** 0962.218.175

**a:** Trường Đại học Thủy lợi, 175 Tây Sơn, P. Kim Liên, Hà Nội, Việt Nam.

**e:** dvdat854@gmail.com

**f:** fb.com/854DAT