# H2R_Hand

Điều khiển bàn tay robot bằng **bàn tay phải của người** qua **hai camera**.

Dự án gồm ba phần:

1. **Mô hình 2D**: mạng CNN (ResNet + heatmap) tìm 7 điểm trên bàn tay trong từng ảnh: ngón cái, trỏ, giữa, nhẫn, út, tâm lòng bàn tay, cổ tay.
2. **Ghép 3D**: kết hợp 7 điểm 2D của hai camera (một camera bên trái, một camera phía trên) thành toạ độ 3D (cm).
3. **Trạng thái bàn tay**: từ toạ độ 3D tính ra 5 ngón gập hay duỗi (vector nhị phân) và 3 góc cổ tay (yaw, pitch, roll) để gửi cho robot.

Hệ trục toạ độ: **x** sang trái, **y** về phía trước (dọc cẳng tay), **z** lên trên.

---

## 1. Cấu trúc thư mục

```
H2R_Hand/                       <- thư mục gốc của dự án (TÊN PHẢI LÀ H2R_Hand)
├── .vscode/                    cấu hình VS Code
├── .gitignore
├── README.md
├── driver/                     ảnh dữ liệu và mô hình so sánh (KHÔNG có trên Git, tải từ Google Drive)
│   ├── coco_keypoint/          nhãn (file COCO xuất từ CVAT)
│   ├── IMG/                    ảnh huấn luyện
│   └── models/                 mô hình so sánh có sẵn
├── git/                        phần được quản lý trên Git
│   ├── code/                   mã nguồn
│   │   ├── capture/            chụp ảnh từ hai camera
│   │   ├── check/              kiểm tra GPU, xem ảnh tăng cường, rà soát nhãn, quét dự án
│   │   ├── common/             thư viện dùng chung (cấu hình, dữ liệu, mô hình, ghép 3D, trạng thái bàn tay)
│   │   ├── train/              huấn luyện
│   │   ├── test/               đánh giá, so sánh, chạy trực tiếp, ghép 3D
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

## 10. Giới hạn đã biết

- Mô hình 2D hay nhầm ngón cái với ngón út khi bàn tay dựng đứng (camera trên nhìn dọc theo ngón tay). Khi đó roll không đáng tin.
- Hệ số cm/pixel là cố định (mô hình trực giao), nên đúng nhất khi tay ở khoảng 50 cm và không dịch chuyển nhiều theo chiều sâu.
- Yaw và pitch tính từ vector cổ tay – lòng bàn tay (khoảng 5 cm) nên nhạy với sai số; thường nhỏ hơn góc thật.
- Ngưỡng ngón tay và hệ số hiệu chuẩn phụ thuộc vào bàn tay và cách đặt camera. Mỗi người dùng nên hiệu chuẩn lại.

---

## 11. Gỡ lỗi thường gặp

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

---

## 12. Tác giả

**Đào Văn Đạt**

*Sinh viên - 64KTRB - Trường Đại học Thủy lợi*

***Năm thực hiện: 2026***

----------

**m/z:** 0962.218.175

**a:** Trường Đại học Thủy lợi, 175 Tây Sơn, P. Kim Liên, Hà Nội, Việt Nam.

**e:** dvdat854@gmail.com

**f:** fb.com/854DAT