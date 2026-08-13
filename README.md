# SS-edgeAI: Depth Anything V2 + YOLO11n on Qualcomm QCS8550

SS-edgeAI là ứng dụng Edge AI chạy trực tiếp trên HSPTEK AIBOX-8550 dùng
Qualcomm QCS8550. Ứng dụng kết hợp:

- Depth Anything V2 Small để tạo bản đồ độ sâu tương đối.
- YOLO11n W8A16 để phát hiện người và các vật thể indoor.
- Qualcomm QNN/HTP để chạy cả hai model trên NPU.
- Gradio để xem camera, depth map, bounding box và thông tin độ sâu.
- Tracking và thông báo giọng nói tiếng Việt qua trình duyệt.

Máy Windows chỉ dùng để quản lý source code, ADB và hiển thị giao diện. Inference
cuối cùng chạy trên NPU của AIBOX, không chạy trên máy Windows.

## 1. Kết quả hiện tại

Pipeline đã được kiểm tra trực tiếp trên AIBOX:

| Thành phần | Trạng thái |
|---|---|
| Depth Anything V2 persistent QNN | PASS |
| YOLO11n W8A16 persistent QNN | PASS |
| Camera USB `/dev/video2` | PASS |
| Bounding box + class + center-pixel depth | PASS |
| Tracking và chống thông báo lặp | PASS |
| Gradio trên cổng 7860 | PASS |
| Unit/regression test | 11/11 PASS |

Hiệu năng tham khảo trên thiết bị hiện tại:

| Pipeline | FPS |
|---|---:|
| Depth + YOLO chạy tuần tự ban đầu | 8.4–9.4 |
| Chạy hai graph trên cùng frame | 10.57 |
| Latest-result scheduling, YOLO mỗi 2 frame | 11.29 |
| Latest-result scheduling, YOLO mỗi 3 frame | 11.60 |

YOLO HTP execute khoảng 5.5 ms khi không phải chờ graph Depth. Depth HTP execute
khoảng 58 ms và hiện là nút thắt chính. FPS thực tế có thể thay đổi theo cảnh,
camera, nhiệt độ thiết bị và mức logging.

## 2. Kiến trúc

```text
USB camera
    |
    +--> latest camera frame
            |
            +--> Depth preprocessing --> persistent QNN Depth context --+
            |                                                         |
            +--> YOLO preprocessing  --> persistent QNN YOLO context --+
                                                                      |
                                                    detection/depth fusion
                                                                      |
                                              depth map + boxes + labels
                                                                      |
                                                       Gradio + browser TTS
```

Hai QNN context chỉ được load một lần. Depth được ưu tiên trên mọi frame; YOLO
chạy nền mỗi ba frame và giao diện dùng kết quả detection mới nhất. Frame camera
cũ bị bỏ thay vì tích lũy thành hàng đợi.

## 3. Cấu trúc project

```text
SS-edgeAI/
├── docs/                       Tài liệu thiết kế và kế hoạch
├── models/
│   ├── depth_anything_v2_small/
│   └── yolo11n/
├── native/qnn_depth_runner/    Persistent QNN runner C++ dùng chung
├── scripts/                    Build, validate và benchmark
├── src/
│   ├── core/                   Cấu hình
│   ├── data/                   Depth pre/post-processing
│   ├── detection/              YOLO, fusion, tracking và announcement
│   ├── models/                 Các inference backend
│   ├── ui/                     Gradio demo
│   └── utils/                  Camera, benchmark và visualization
└── requirements.txt
```

## 4. Yêu cầu

### Máy Windows

- Windows 10/11 và PowerShell.
- Git.
- Android Platform Tools (`adb.exe`).
- Python 3.12 cho phát triển local; không thay đổi system Python khác.
- Qualcomm AI Runtime SDK 2.45.0.260326 nếu cần chuyển matching QNN headers lên
  AIBOX để build native runner.

Đường dẫn SDK đã kiểm tra trên máy phát triển:

```text
C:\Qualcomm\AIStack\QAIRT\2.45.0.260326\include\QNN
```

### AIBOX

- AIBOX-8550/QCS8550 chạy Linux `aarch64`.
- QAIRT runtime tại `/opt/qairt-2.45`.
- QNN runtime API 2.34.
- `cmake`, `g++`, Git và Python 3.10+.
- Quyền truy cập HTP/FastRPC.
- USB camera; project mặc định dùng `/dev/video2`.

Các thư viện runtime quan trọng:

```text
/opt/qairt-2.45/lib/aarch64-oe-linux-gcc11.2/libQnnHtp.so
/opt/qairt-2.45/lib/aarch64-oe-linux-gcc11.2/libQnnSystem.so
/opt/qairt-2.45/lib/hexagon-v73/unsigned
```

Không cần cài QNN SDK đầy đủ vào project. AIBOX chỉ cần runtime có sẵn và thư
mục `include/QNN` đúng phiên bản để biên dịch runner.

## 5. Chuẩn bị project trên Windows

Mở PowerShell:

```powershell
Set-Location D:\projects\summer-school-project
git clone https://github.com/AnhKhoa585/SS-edgeAI.git
Set-Location .\SS-edgeAI
```

Nếu project đã tồn tại:

```powershell
Set-Location D:\projects\summer-school-project\SS-edgeAI
git status
git pull --ff-only
```

Nếu `git status` có thay đổi chưa commit, không pull hoặc reset một cách mù
quáng. Hãy commit/stash thay đổi cần giữ trước.

### Virtual environment phát triển local

Không cần activate venv; có thể gọi Python 3.12 trực tiếp:

```powershell
py -3.12 -m venv .venv
$PY = "$PWD\.venv\Scripts\python.exe"
& $PY -m pip install --upgrade pip
& $PY -m pip install -r requirements.txt
```

Kiểm tra:

```powershell
& $PY --version
& $PY -m unittest discover -s scripts\test -p "test_*.py" -v
```

Local environment dùng cho phát triển và test Python. Chế độ `--backend npu`
chỉ chạy trên AIBOX có QNN/HTP runtime.

## 6. Kết nối AIBOX bằng ADB

Trong PowerShell, đặt đúng đường dẫn Platform Tools:

```powershell
$ADB = "D:\platform-tools-latest-windows\platform-tools\adb.exe"
& $ADB devices -l
```

Kết quả phải hiển thị thiết bị ở trạng thái `device`, ví dụ:

```text
ed22af37    device product:kalama-qti-distro-ubuntu-fullstack-debug
```

Vào shell:

```powershell
& $ADB shell
```

Các lệnh từ phần tiếp theo có nhãn **AIBOX shell** và phải chạy trong shell
Linux, không chạy trực tiếp trong PowerShell.

## 7. Clone hoặc cập nhật source trên AIBOX

### Cài mới — AIBOX shell

```bash
cd /root
git clone https://github.com/AnhKhoa585/SS-edgeAI.git
cd /root/SS-edgeAI
```

### Project đã tồn tại — AIBOX shell

```bash
cd /root/SS-edgeAI
git status --short
git pull --ff-only
```

Chỉ dùng `git pull --ff-only` khi các file tracked trên box sạch. Không dùng
`git reset --hard` nếu trên box còn thay đổi cần giữ.

## 8. Kiểm tra model artifact

Chạy trên **AIBOX shell**:

```bash
cd /root/SS-edgeAI

test -f models/depth_anything_v2_small/model_qnn/model.serialized.bin \
  && echo "Depth context: PASS" \
  || echo "Depth context: MISSING"

test -f models/yolo11n/model_qnn/yolo11n-w8a16.serialized.bin \
  && echo "YOLO context: PASS" \
  || echo "YOLO context: MISSING"

sha256sum models/yolo11n/model_qnn/yolo11n-w8a16.serialized.bin
```

SHA-256 mong đợi cho YOLO context:

```text
f7b2c8dff2bd3762a4a6801afa4c238ce88777155a68a6196429231b59ee4c48
```

Tensor YOLO:

- Input: `images`, UFIXED16, `[1,640,640,3]`.
- Output: `output0`, UFIXED16, `[1,84,8400]`.
- Runtime IPC dùng native `uint16` để tránh chuyển đổi float không cần thiết.

## 9. Chuẩn bị Python trên AIBOX

Project dùng interpreter riêng, không cài package vào system Python.

Nếu venv đã tồn tại:

```bash
PY=/data/local/tmp/yolo-gradio-venv/bin/python
test -x "$PY" && "$PY" --version
```

Nếu chưa có venv:

```bash
python3 -m venv /data/local/tmp/yolo-gradio-venv
PY=/data/local/tmp/yolo-gradio-venv/bin/python
"$PY" -m pip install --upgrade pip
"$PY" -m pip install "numpy<2" "opencv-python>=4.8" "gradio>=5,<6" "psutil>=5.9"
```

Không cần PyTorch hoặc Ultralytics để chạy hai QNN context đã compile.

Kiểm tra package:

```bash
"$PY" -c 'import cv2, gradio, numpy; print("OpenCV", cv2.__version__); print("Gradio", gradio.__version__); print("NumPy", numpy.__version__)'
```

## 10. Chuyển matching QAIRT headers lên AIBOX

AIBOX runtime không chứa đầy đủ development headers. Runner phải được build với
headers QAIRT 2.45.0.260326, QNN API 2.34.

Không sử dụng:

```text
/opt/qcom/qirp-sdk/include
```

Thư mục này là API 2.21 và không khớp runtime 2.34.

Chạy trên **Windows PowerShell**:

```powershell
$ADB = "D:\platform-tools-latest-windows\platform-tools\adb.exe"
$QNN_HEADERS = "C:\Qualcomm\AIStack\QAIRT\2.45.0.260326\include\QNN"

Test-Path "$QNN_HEADERS\QnnInterface.h"
Test-Path "$QNN_HEADERS\HTP\QnnHtpDevice.h"
Test-Path "$QNN_HEADERS\System\QnnSystemInterface.h"

& $ADB shell "mkdir -p /root/qairt-2.45-sdk/include"
& $ADB push $QNN_HEADERS /root/qairt-2.45-sdk/include/
```

Sau đó kiểm tra trong **AIBOX shell**:

```bash
QNN_HEADERS=/root/qairt-2.45-sdk/include/QNN

test -f "$QNN_HEADERS/QnnInterface.h" && echo "Core headers: PASS"
test -f "$QNN_HEADERS/HTP/QnnHtpDevice.h" && echo "HTP headers: PASS"
test -f "$QNN_HEADERS/System/QnnSystemInterface.h" && echo "System headers: PASS"

printf '#include <QnnInterface.h>\n' |
  g++ -I"$QNN_HEADERS" -dM -E -x c++ - |
  grep -E 'QNN_API_VERSION_(MAJOR|MINOR|PATCH)'
```

Kết quả phải chứa:

```text
QNN_API_VERSION_MAJOR 2
QNN_API_VERSION_MINOR 34
```

## 11. Build persistent QNN runner

Chạy trên **AIBOX shell**:

```bash
cd /root/SS-edgeAI

QAIRT_ROOT=/opt/qairt-2.45 \
QNN_INCLUDE_DIR=/root/qairt-2.45-sdk/include/QNN \
bash scripts/build_qnn_runner.sh
```

Kết quả mong đợi:

```text
Built persistent QNN runner: /root/SS-edgeAI/build/qnn_depth_runner/qnn_depth_runner
```

Kiểm tra executable:

```bash
build/qnn_depth_runner/qnn_depth_runner --help
```

Runner hỗ trợ hai giao thức:

- Float32 IPC cho Depth Anything V2.
- Native `uint16` IPC với `--raw-io` cho YOLO11n W8A16.

## 12. Kiểm tra camera

Liệt kê camera trên **AIBOX shell**:

```bash
ls -l /dev/video*
command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices
```

Test `/dev/video2`:

```bash
PY=/data/local/tmp/yolo-gradio-venv/bin/python

"$PY" -c 'import cv2; c=cv2.VideoCapture(2); print("opened=", c.isOpened()); ok, f=c.read(); print("read=", ok, "shape=", None if f is None else f.shape); c.release()'
```

Kết quả mong đợi:

```text
opened= True
read= True shape= (720, 1280, 3)
```

Nếu camera nằm ở index khác, thay `--camera 2` trong các lệnh bên dưới.

## 13. Validate Depth + YOLO trên NPU

Chạy trên **AIBOX shell**:

```bash
cd /root/SS-edgeAI
PY=/data/local/tmp/yolo-gradio-venv/bin/python

"$PY" -u -m scripts.validate_depth_yolo \
  --camera 2 \
  --confidence 0.45 \
  --warmup 4 \
  --runs 30 \
  --detection-interval 3
```

Kết quả thành công có dạng:

```text
DEPTH + YOLO VALIDATION: PASS
detections=...
runs=30 warmup=4 scheduling=latest-result detection_interval=3
depth_ms_mean=...
yolo_ms_mean=...
total_ms_mean=...
fps=...
```

Ảnh kiểm tra được lưu tại:

```text
/root/SS-edgeAI/data/output/depth_yolo_validation.jpg
```

Có thể kéo ảnh về Windows:

```powershell
& $ADB pull /root/SS-edgeAI/data/output/depth_yolo_validation.jpg .
```

## 14. Chạy Gradio demo

### Chạy foreground để xem log — AIBOX shell

```bash
cd /root/SS-edgeAI
mkdir -p logs

/data/local/tmp/yolo-gradio-venv/bin/python -u \
  -m src.ui.demo_app \
  --backend npu \
  --camera 2 \
  --port 7860 \
  2>&1 | tee logs/gradio-yolo.log
```

Giữ terminal này mở. Khi thành công sẽ thấy:

```text
QNN_PERSISTENT_READY backend=HTP ... context_loads=1
Running on local URL: http://0.0.0.0:7860
```

YOLO context được khởi tạo khi người dùng bật detection và bắt đầu camera.

### Forward cổng từ Windows

Mở PowerShell khác:

```powershell
$ADB = "D:\platform-tools-latest-windows\platform-tools\adb.exe"
& $ADB forward tcp:17860 tcp:7860
& $ADB forward --list
```

Mở trình duyệt:

```text
http://127.0.0.1:17860
```

Trong tab **Camera → AI Box Camera**:

1. Giữ backend là `npu`.
2. Bật `YOLO11n indoor detection`.
3. Đặt confidence ban đầu là `0.45`.
4. Nhấn **Start AI Box Camera Stream**.
5. Chỉ bật browser speech sau khi video đã chạy ổn định.

### Chạy background — AIBOX shell

```bash
cd /root/SS-edgeAI
mkdir -p logs

setsid -f /data/local/tmp/yolo-gradio-venv/bin/python -u \
  -m src.ui.demo_app \
  --backend npu \
  --camera 2 \
  --port 7860 \
  > logs/gradio-yolo.log 2>&1 < /dev/null
```

Kiểm tra:

```bash
pgrep -af 'src.ui.demo_app'
tail -f /root/SS-edgeAI/logs/gradio-yolo.log
```

Để dừng, tìm PID bằng `pgrep` rồi dừng đúng process:

```bash
pgrep -af 'src.ui.demo_app'
kill <PID>
```

## 15. Sử dụng giao diện

### YOLO indoor detection

Các class mặc định:

```text
person, chair, dining table, couch, bed, tv, laptop, cell phone,
bottle, cup, book, clock, vase, refrigerator, microwave, oven, sink
```

Mỗi detection hiển thị:

```text
class #track_id confidence rel=relative_depth
```

Ví dụ:

```text
person #2 0.91 rel=3.624
chair #5 0.78 rel=4.210
```

`rel` được lấy từ đúng pixel ở tâm bounding box trên raw depth map đã resize về
kích thước frame.

### Khoảng cách ước lượng theo mét (tùy chọn)

Model Depth Anything V2 đang deploy là relative-depth, do đó **không** được tự
nhân `rel` với một hằng số để ra mét. Để demo khoảng cách gần đúng với đúng
camera và góc đặt hiện tại, đo bằng thước tối thiểu hai mốc rồi đặt biến môi
trường trước khi khởi động Gradio:

```bash
# Định dạng: raw relative depth : khoảng cách đo thực tế (m)
export SS_EDGEAI_DISTANCE_CALIBRATION='3.82:1.0, 2.47:2.0, 1.61:3.0'
```

Lấy các số raw bằng nhãn `rel=...` khi chưa đặt biến này. Khi calibration hợp
lệ, nhãn chuyển sang ví dụ `~1.8m`; dấu `~` nghĩa là ước lượng nội suy cục bộ.
Ngoài khoảng giá trị đã đo, hệ thống quay về `rel=...` thay vì ngoại suy bừa.
Calibration phải làm lại nếu thay camera, độ cao/góc camera hoặc bối cảnh demo.

### Thông báo qua loa

Bật **Đọc thông báo bằng loa trình duyệt** để phát câu tiếng Việt trên máy đang
mở Gradio. Tracking yêu cầu detection ổn định qua nhiều lần cập nhật và dùng
cooldown để không đọc lặp ở mọi frame.

Trình duyệt có thể yêu cầu người dùng tương tác với trang trước khi cho phép
phát âm thanh. Hiện tại âm thanh phát qua trình duyệt, chưa phát trực tiếp qua
loa vật lý của AIBOX.

### Ước lượng vóc dáng

Tính năng này mặc định tắt. Bật **Ước lượng vóc dáng (thử nghiệm)** để hiển thị
`frame: slim-ish`, `frame: balanced` hoặc `frame: broad-ish` bên cạnh khung
người. Đây chỉ là heuristic hình ảnh thô, không phải model
đo BMI hoặc tình trạng sức khỏe. Hệ thống trả `unknown` khi người:

- Bị cắt khỏi frame.
- Đang ngồi hoặc có tư thế không phù hợp.
- Quá nhỏ hoặc bị che khuất.
- Không đủ độ tin cậy.

Không sử dụng kết quả này để kết luận cân nặng, BMI, béo phì hoặc bệnh lý.

## 16. Chạy test

### Windows PowerShell

```powershell
Set-Location D:\projects\summer-school-project\SS-edgeAI
$PY = "$PWD\.venv\Scripts\python.exe"

& $PY -m compileall -q src scripts
& $PY -m unittest discover -s scripts\test -p "test_*.py" -v
git diff --check
```

### Depth persistent benchmark — AIBOX shell

```bash
cd /root/SS-edgeAI

/data/local/tmp/yolo-gradio-venv/bin/python \
  -m scripts.benchmark_qnn_persistent \
  --warmup 2 \
  --runs 50 \
  --profile
```

### Depth persistent vs legacy validation — AIBOX shell

```bash
cd /root/SS-edgeAI
/data/local/tmp/yolo-gradio-venv/bin/python -m scripts.validate_qnn_persistent
```

## 17. Troubleshooting

### `QnnDevice_create failed with status 14001`

Nguyên nhân thường là runtime, HTP stub/skel hoặc headers không khớp. Kiểm tra:

```bash
test -f /opt/qairt-2.45/lib/aarch64-oe-linux-gcc11.2/libQnnHtp.so
test -f /opt/qairt-2.45/lib/aarch64-oe-linux-gcc11.2/libQnnSystem.so
test -f /root/qairt-2.45-sdk/include/QNN/QnnInterface.h
```

Runner này yêu cầu headers API 2.34. Build script chủ động từ chối API 2.21.

### Camera mở được nhưng hình đen

USB webcam có thể cần vài giây để ổn định exposure. Kiểm tra process đang giữ
camera:

```bash
fuser -v /dev/video2
```

Đảm bảo không có hai ứng dụng cùng mở `/dev/video2`. Dừng demo cũ rồi chạy lại.

### Camera không nằm ở `/dev/video2`

```bash
v4l2-ctl --list-devices
ls -l /dev/video*
```

Sau đó chạy với index đúng, ví dụ `--camera 0`.

### Gradio báo cổng đang được sử dụng

```bash
ss -lntp | grep ':7860'
pgrep -af 'src.ui.demo_app'
```

Dừng đúng PID cũ hoặc dùng một cổng khác.

### Trang web không mở trên Windows

```powershell
& $ADB devices -l
& $ADB forward --list
& $ADB forward tcp:17860 tcp:7860
```

Kiểm tra Gradio vẫn chạy trên box:

```bash
ss -lntp | grep ':7860'
tail -n 100 /root/SS-edgeAI/logs/gradio-yolo.log
```

### Không thấy detection

- Đảm bảo checkbox YOLO đã bật trước khi nhấn Start.
- Tăng ánh sáng và đưa vật thể rõ hơn vào camera.
- Thử giảm confidence từ `0.45` xuống `0.30`.
- Kiểm tra log có dòng context YOLO `graph=yolo11n` và `protocol=native`.

### Depth không phải khoảng cách mét

Depth Anything V2 hiện cho relative depth. Giá trị `d=...` chỉ dùng so sánh vị
trí tương đối trong cảnh. Muốn hiển thị mét cần hiệu chuẩn riêng với camera và
các khoảng cách đo thực tế.

## 18. Giới hạn hiện tại và bước tiếp theo

- Depth là relative depth, chưa phải metric distance.
- Browser speech chưa phải phát trực tiếp qua loa AIBOX.
- Ước lượng vóc dáng chưa dùng pose/segmentation hoặc classifier chuyên dụng.
- Depth model là bottleneck hiệu năng chính.
- Tối ưu tiếp theo có thể gồm zero-copy/DMA-BUF, giảm copy depth tensor, giảm
  input hoặc quantize/đổi Depth model sau khi đo chất lượng.

Kế hoạch kỹ thuật chi tiết nằm tại
[`docs/yolo_depth_speech_integration_plan.md`](docs/yolo_depth_speech_integration_plan.md).

## 19. An toàn Git

Project không tự commit. Trước khi push:

```powershell
git status
git diff --check
git diff --cached --check
```

Không commit `.venv/`, log runtime hoặc file output trong `data/output/`.
