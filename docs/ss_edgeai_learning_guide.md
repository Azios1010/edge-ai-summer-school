# SS-edgeAI Learning Guide

> Tài liệu tự học cho project **Depth Anything V2 + YOLO11n trên Qualcomm
> QCS8550/AIBOX-8550**. Nội dung bám theo source và artifact hiện tại. Với
> runtime, tensor metadata và log thực tế trên AIBOX luôn là nguồn sự thật.

## 1. Bức tranh lớn

Project là demo Edge AI indoor. Camera gắn với AIBOX tạo frame; hai model cùng
chạy bằng QNN HTP/NPU:

1. **Depth Anything V2 Small** tạo depth map cho toàn ảnh.
2. **YOLO11n** tìm object indoor như person, chair, dining table, bed, TV và
   laptop.

Python gộp hai output, vẽ bounding box lên depth map, lấy depth tại tâm box,
theo dõi object để giảm nhấp nháy và tùy chọn tạo câu tiếng Việt cho browser.

~~~text
Camera AIBOX (/dev/video2)
          |
          v
CameraStream: chỉ giữ frame mới nhất
          |
    +-----+-----+
    |           |
    v           v
Depth QNN    YOLO QNN
HTP runner   HTP runner
    |           |
    +-----+-----+
          |
          v
fusion -> tracking -> depth overlay -> Gradio :7860
                                         |
                                      adb forward
                                         |
                                         v
                              Browser Windows + browser speech
~~~

Điểm mấu chốt: Depth context hiện tại cho **relative depth**, không phải metre
thật. Nó trả lời tốt câu “vật nào gần hơn” nhưng không tự cho biết “vật cách
camera bao nhiêu m”.

## 2. Phần cứng và runtime

| Thành phần | Vai trò |
| --- | --- |
| Windows PC | Viết code, Git, QAIRT SDK host, ADB và mở web UI. Không phải máy benchmark NPU cuối cùng. |
| AIBOX-8550 | Linux target chạy camera, QAIRT runtime, native runner và inference. |
| Qualcomm QCS8550 | SoC trên AIBOX. |
| HTP | Qualcomm accelerator thực thi neural-network graph. |
| DSP/FastRPC | Đường CPU host ↔ DSP/HTP. Sai thư viện/skeleton có thể làm model chưa chạy đã lỗi. |
| Camera | Thường dùng index 2 (/dev/video2), cần probe lại nếu đổi camera/boot. |

### QAIRT, QNN và context binary

- **QAIRT**: Qualcomm AI Runtime SDK/runtime.
- **QNN**: API/runtime graph, tensor và backend thuộc QAIRT.
- **HTP backend**: libQnnHtp.so, đưa graph xuống accelerator.
- **Context binary**: model.serialized.bin, graph đã serialize cho backend và
  target; không phải ONNX thô.
- **FastRPC**: IPC CPU ↔ DSP, liên quan libcdsprpc.so, stub/skel và firmware.

Lỗi QnnDevice_create status 14001, DspTransport hoặc Failed to load skel là
runtime/device transport problem. Đừng vội đổi Python, YOLO hay ONNX khi control
test QNN còn không khởi tạo được.

### Framework và tool theo từng tầng

| Tầng | Công nghệ | Dùng để làm gì trong project? |
| --- | --- | --- |
| Model research/export | PyTorch + Transformers | Load checkpoint Hugging Face, tạo reference output, export ONNX. |
| Portable model format | ONNX + ONNX Runtime | Kiểm tra graph/model output trên host; ONNX là input cho QNN converter. |
| Qualcomm deployment | QAIRT 2.45 + QNN | Convert, tạo context, load HTP backend và execute trên AIBOX. |
| Native runtime | C++17 + CMake | Runner persistent, quản lý QNN API và binary IPC hiệu quả. |
| Application code | Python 3.10 trên AIBOX | Pipeline, preprocessing, tracking, UI integration. |
| Image/video | OpenCV + NumPy | Camera, BGR/RGB, resize, letterbox, overlay, tensor buffers. |
| UI | Gradio | Web interface, stream, toggles, status display. |
| Browser audio | Web Speech API | Đọc câu tiếng Việt qua loa Windows browser. |
| Device bridge | Android Platform Tools / ADB | Shell, deploy file, port forwarding Windows ↔ AIBOX. |
| Source control | Git + GitHub | Review thay đổi, push/pull code theo commit. |

Nguyên tắc kiến trúc: Python không cần gọi QNN API trực tiếp trong mỗi frame.
Python chịu orchestration; C++ persistent runner chịu QNN lifecycle và byte I/O;
HTP chịu neural-network compute.

### Lifecycle của một frame

1. Camera thread đọc BGR frame mới nhất, bỏ frame cũ khi inference đang bận.
2. Pipeline resize frame display, gửi một bản vào Depth preprocessing.
3. Depth persistent runner nhận binary tensor, execute context HTP và trả raw
   depth tensor.
4. Cùng lúc hoặc mỗi ba frame, YOLO nhận RGB letterbox 640, trả boxes/classes.
5. Fusion undo letterbox, resize raw depth về frame shape và sample tâm box.
6. Tracker cấp track ID, quyết định event có ổn định đủ để nói hay chưa.
7. UI tạo depth colormap, vẽ overlay, ghép cạnh RGB và yield lại Gradio.
8. Nếu event hợp lệ và speech được bật, browser nhận JSON rồi gọi
   speechSynthesis.

## 3. Bản đồ source

~~~text
SS-edgeAI/
├── models/
│   ├── depth_anything_v2_small/       # ONNX và QNN Depth context
│   └── yolo11n/                       # QNN YOLO11n W8A16 context
├── native/qnn_depth_runner/           # persistent runner C++17
├── scripts/                           # build, export, validate, benchmark, tests
├── src/
│   ├── core/                          # config
│   ├── data/                          # pre/postprocess
│   ├── models/                        # CPU/NPU estimator abstraction
│   ├── detection/                     # YOLO/fusion/tracking/voice/body frame
│   ├── ui/                            # Gradio app
│   └── utils/                         # camera, benchmark, visualization
└── docs/
~~~

| Thành phần | File chính | Nhiệm vụ |
| --- | --- | --- |
| Cấu hình | src/core/config.py | Model paths, YOLO thresholds/interval, biến calibration. |
| Input/output Depth | src/data/preprocess.py, postprocess.py | RGB, resize/layout, raw depth → ảnh màu hiển thị. |
| Chọn backend | src/models/__init__.py | Ưu tiên persistent QNN; explicit NPU không âm thầm fallback CPU. |
| Persistent IPC | src/models/qnn_persistent_estimator.py | Spawn runner, stdin/stdout binary, timeout, log, shutdown. |
| QNN native | native/qnn_depth_runner/main.cpp | Load backend/system/context, device/graph/tensor, execute loop. |
| YOLO | src/detection/yolo11.py | Letterbox, W8A16 I/O, indoor filtering, class-aware NMS. |
| Fusion | src/detection/fusion.py | Box center → raw depth, overlay. |
| Tracking | src/detection/tracking.py | IoU tracking, confirmation, cooldown. |
| Body-frame | src/detection/body_build.py | Heuristic vui cho person, có thể abstain. |
| Khoảng cách | src/detection/distance.py | Nội suy calibration cục bộ, không ngoại suy. |
| Câu nói | src/detection/announcements.py | Text tiếng Việt + browser speech JSON. |
| Orchestrator | src/detection/pipeline.py | Depth, YOLO scheduling, fusion, tracking. |
| Giao diện | src/ui/demo_app.py | Gradio, camera stream, lifecycle models. |
| Camera | src/utils/camera.py | Capture thread, newest-frame policy. |

## 4. Mô hình và tensor contract

### 4.1 Depth Anything V2 Small deploy hiện tại

| Thuộc tính | Giá trị |
| --- | --- |
| Checkpoint family | depth-anything/Depth-Anything-V2-Small-hf |
| Ý nghĩa output | Relative depth |
| QNN Python input | float32 NHWC [1, 518, 518, 3] |
| QNN Python output | float32 NCHW [1, 1, 518, 518] |
| Context | models/depth_anything_v2_small/model_qnn/model.serialized.bin |

raw_depth dùng cho logic/fusion. postprocess() tạo bản copy min-max normalize và
inferno colormap để con người nhìn được:

~~~text
raw depth ──────► sample tâm box / relative logic / calibration
    |
    └───────────► min-max normalize mỗi frame ─► color depth map
~~~

Vì visualization normalize mỗi frame, màu giữa hai frame không phải scale mét
ổn định. Không lấy pixel từ depth color image để tính khoảng cách.

### 4.2 YOLO11n deploy hiện tại

| Thuộc tính | Giá trị |
| --- | --- |
| Input image | RGB letterbox 640×640 |
| QNN input | native uint16, [1, 640, 640, 3] |
| QNN output | native uint16, [1, 84, 8400] |
| Artifact | yolo11n-w8a16.serialized.bin |
| Quantization | W8A16 |
| Lọc class | person, chair, couch, plant, bed, dining table, TV, laptop, phone, bottle, cup, book, clock, vase, refrigerator, microwave, oven, sink |

Lọc indoor class giảm decode/NMS/overlay. Nó không giảm backbone neural network
đã compile, vì model vẫn tạo score cho toàn bộ COCO classes.

### 4.3 Layout, color và dtype

- **NCHW** = batch, channel, height, width. ONNX Depth gốc từ PyTorch dùng
  [1, 3, 518, 518].
- **NHWC** = batch, height, width, channel. Context Depth deploy hiện nhận
  [1, 518, 518, 3] ở Python IPC.
- OpenCV camera cho **BGR**; model thường muốn **RGB**.
- float32 IPC không chứng minh graph QNN nội bộ float; runner native có thể
  convert theo quantization metadata context.

Khi dùng context mới, xác minh đủ: tên tensor, shape, layout, dtype và
quantization scale/offset. Không đoán từ extension .bin.

## 5. Preprocessing và ONNX export

torch.randn(1, 3, 518, 518) trong torch.onnx.export() chỉ là dummy tensor để
trace graph. Nó không phải ảnh input thực.

Pipeline checkpoint Hugging Face tham chiếu cần cùng các nguyên tắc:

1. BGR camera → RGB.
2. Resize policy phù hợp, thường cần multiple-of-14.
3. /255 rescale.
4. ImageNet mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225].
5. Layout chính xác.

Nhánh CPU có normalization. Nhánh NPU hiện gửi RGB /255 NHWC theo contract
artifact đang chạy. Với model/context mới, cần biết normalization đang nằm trong
ONNX graph hay Python. Không tự đổi preprocessing 518 đang chạy chỉ vì processor
Hugging Face khác: trước tiên so cùng ảnh qua PyTorch, ONNX và QNN.

~~~text
PyTorch input == ONNX input == QNN input
~~~

Sai một bước trong chuỗi này có thể cho output nhìn “có màu” nhưng số depth đã
không còn ý nghĩa.

## 6. ONNX → QNN context

~~~text
Hugging Face weights
      | torch.onnx.export
      v
ONNX (+ .data external weights)
      | qnn-onnx-converter
      v
QNN C++ / IR
      | qnn-model-lib-generator
      v
target model library
      | qnn-context-binary-generator + HTP backend
      v
model.serialized.bin cho AIBOX
~~~

Context binary phải được build bằng QAIRT phù hợp target. Windows SDK hiện được
cài tại:

~~~text
C:\Qualcomm\AIStack\QAIRT\2.45.0.260326
~~~

AIBOX runtime dùng /opt/qairt-2.45. Native C++ runner build trên AIBOX cần
header QNN API **2.34**, phù hợp runtime 2.45. Header cũ ở
/opt/qcom/qirp-sdk/include là API 2.21, không được mix.

Header khớp đã dùng:

~~~text
/root/qairt-2.45-sdk/include/QNN
~~~

Build runner:

~~~bash
cd /root/SS-edgeAI
QAIRT_ROOT=/opt/qairt-2.45 \
QNN_INCLUDE_DIR=/root/qairt-2.45-sdk/include/QNN \
bash scripts/build_qnn_runner.sh
~~~

CMakeLists.txt và build script cố ý fail nếu header API không phải 2.34. Đó là
guardrail cần giữ, không phải lỗi nên bypass.

## 7. Persistent QNN runner

Cách legacy chạy qnn-net-run mỗi frame sẽ spawn process, load context và đọc/ghi
files lặp lại. Nó tốt để control smoke test, nhưng chậm cho real-time.

Project dùng process persistent:

1. Python spawn build/qnn_depth_runner/qnn_depth_runner một lần.
2. C++ load libQnnHtp.so, libQnnSystem.so, device, context và graph một lần.
3. Python ghi fixed-size bytes input qua stdin.
4. C++ execute QNN rồi trả fixed-size output qua stdout.
5. Log đi stderr để không phá binary output protocol.
6. close() đóng stdin và stop child process an toàn.

QNN_PERSISTENT_READY xác nhận native runner thật sự sẵn sàng. Log
QNN_EXECUTE frame=N qnn_execute_ms=... là timing execute hữu ích hơn chỉ nhìn
FPS UI.

Persistent runner loại startup/file-I/O lặp, nhưng không thể biến core network
58 ms thành 5 ms. Muốn tăng mạnh phải giảm compute graph/resolution hoặc model.

## 8. YOLO + depth fusion

1. YOLO letterbox frame sang 640×640 và lưu LetterboxTransform.
2. Decode output, undo padding/scale để box quay về tọa độ camera frame.
3. Raw depth được resize về đúng height/width camera frame.
4. attach_center_depth() clamp và lấy pixel tại tâm box.
5. Detection nhận relative_depth, normalized_depth; nếu calibration hợp lệ còn
   có estimated_distance_m.
6. Overlay vẽ box, center dot và label lên depth map màu.

Center-pixel là rule hiện tại. Nó có thể rơi vào background hoặc chi tiết xấu.
Bản nâng cấp sau này có thể lấy median patch nhỏ quanh tâm/vùng đáy box, nhưng
phải ghi rõ vì đó là thay đổi thuật toán.

## 9. Relative depth, estimated metres và metric model

### 9.1 Không có hằng số ma thuật

Không có K chung cho mọi scene để metres = relative_depth × K thành đúng.
Relative depth thay đổi theo model, preprocessing và scene.

### 9.2 Calibration cục bộ trong code

src/detection/distance.py nhận mốc relative_depth:metres:

~~~bash
export SS_EDGEAI_DISTANCE_CALIBRATION='3.82:1.0, 2.47:2.0, 1.61:3.0'
~~~

Đo bằng thước ít nhất hai, nên ba đến năm mốc với **cùng camera/góc demo**.
Trong dải đó code nội suy và hiển thị ~1.8m; ngoài dải nó quay về rel=... thay
vì ngoại suy. Thay camera, độ cao/góc camera hoặc scene lớn thì đo lại.

### 9.3 Metric Indoor là hướng khác

Nếu yêu cầu metre nghiêm túc hơn, dùng
Depth-Anything-V2-Metric-Indoor-Small-hf, export ONNX/context mới, áp đúng
processor và validate bằng thước trên AIBOX. Không có patch Python/C++ nào biến
context relative hiện tại thành model metric thật.

## 10. Body frame, voice và rule-based behavior

body_build.py không phải model y tế. Nó chỉ dùng width/height bounding box của
person đủ lớn, toàn thân, không sát biên frame:

| Internal label | UI demo label |
| --- | --- |
| slender-estimate | frame: slim-ish |
| medium-estimate | frame: balanced |
| broad-estimate | frame: broad-ish |
| unknown | Không hiển thị/không nói body frame |

Với người ngồi, xoay ngang, áo rộng, quá xa hoặc bị che, unknown là output đúng
nhất. Không dùng để kết luận cân nặng, BMI, béo phì hay bệnh lý.

IouTracker là tracker tối giản cho event ổn định, không phải ReID:

- IoU match threshold 0.30.
- Cần 3 hits trước khi nói.
- Một track có cooldown 10 giây.
- Track hết hạn sau 1.5 giây không thấy.
- Mỗi event đọc tối đa hai object.

Khi bật browser speech, ví dụ câu:

~~~text
Đã phát hiện một người dáng mảnh theo ước lượng hình ảnh,
cách khoảng 1 phẩy 8 mét.
~~~

Nếu không calibration, câu nói zone gần/trung bình/xa. Audio dùng Web Speech API
trên browser Windows, chưa phát trực tiếp từ loa vật lý AIBOX.

## 11. Real-time và tối ưu có số đo

CameraStream có capture thread và chỉ giữ frame mới nhất; inference chậm sẽ drop
frame cũ thay vì tăng latency vì queue. DepthDetectionPipeline có latest-result
scheduling: Depth chạy current frame, YOLO có thể chạy background mỗi
YOLO_FRAME_INTERVAL frame (mặc định 3). Box có thể trễ vài frame để UI không
block chờ YOLO từng frame.

Baseline lịch sử trên AIBOX:

| Chỉ số | Giá trị gần đúng |
| --- | ---: |
| Depth QNN execute | 57.9 ms |
| End-to-end Depth | 74.9 ms |
| End-to-end FPS | 13.35 |
| Context initializations | 1 |

Core Depth khoảng 58 ms đặt trần lý thuyết khoảng 17 FPS cho riêng model
execution. Không thể đạt 100 FPS chỉ bằng bỏ text, tăng UI refresh hoặc tăng
YOLO interval.

Thứ tự tối ưu:

1. Đo baseline mới trên AIBOX với warmup và số run giống nhau.
2. Tách qnn_execute_ms, IPC, resize/overlay, camera frame age và UI time.
3. Thử context **song song** input 392×392; không overwrite 518 artifact.
4. So quality raw output và ảnh indoor, rồi benchmark cùng protocol.
5. Sau khi chốt resolution, thử quantization độc lập với calibration images
   indoor thật.
6. Cuối cùng mới cân nhắc model/architecture khác.

Xem quy trình chi tiết trong [depth_resolution_optimization_plan.md](depth_resolution_optimization_plan.md).

### Quantization

YOLO hiện đã W8A16. Depth có float32 IPC nhưng native runner hỗ trợ convert dựa
trên metadata, nên cần inspect context trước khi kết luận graph Depth chưa
quantize. Một experiment quantization tốt giữ nguyên resolution/model, dùng ảnh
camera indoor đại diện để calibrate, tạo artifact mới, so raw-depth quality và
benchmark trước/sau. Calibration ~m phải làm lại vì raw values có thể đổi.

## 12. Chạy project: cheat sheet

### ADB trên Windows

~~~powershell
$ADB = "D:\platform-tools-latest-windows\platform-tools\adb.exe"
& $ADB devices
~~~

Kết quả phải có serial và state device. Nếu list trống, chưa thể adb push,
benchmark hay forward port.

### AIBOX shell và artifact check

~~~powershell
& $ADB shell
su -
cd /root/SS-edgeAI
git rev-parse --short HEAD
~~~

~~~bash
test -f models/depth_anything_v2_small/model_qnn/model.serialized.bin && echo 'Depth: PASS'
test -f models/yolo11n/model_qnn/yolo11n-w8a16.serialized.bin && echo 'YOLO: PASS'
test -x build/qnn_depth_runner/qnn_depth_runner && echo 'Runner: PASS'
~~~

### Camera smoke test

~~~bash
/data/local/tmp/yolo-gradio-venv/bin/python -c \
'import cv2; c=cv2.VideoCapture(2); print("opened=",c.isOpened()); ok,f=c.read(); print("read=",ok,"shape=",None if f is None else f.shape); c.release()'
~~~

### Validation, benchmark, Gradio

~~~bash
cd /root/SS-edgeAI

/data/local/tmp/yolo-gradio-venv/bin/python \
  -m scripts.validate_depth_yolo --backend npu --camera 2

/data/local/tmp/yolo-gradio-venv/bin/python \
  -m scripts.benchmark_qnn_persistent --warmup 10 --runs 50 --profile

/data/local/tmp/yolo-gradio-venv/bin/python -u \
  -m src.ui.demo_app --backend npu --camera 2 --port 7860 \
  2>&1 | tee logs/gradio-yolo.log
~~~

Forward browser port từ Windows:

~~~powershell
& $ADB forward tcp:17860 tcp:7860
& $ADB forward --list
~~~

Mở http://127.0.0.1:17860.

## 13. Debug theo tầng

| Triệu chứng | Tầng cần kiểm tra trước |
| --- | --- |
| adb devices trống | USB, ADB service, box boot/transport. |
| 14001, DspTransport, load skel | QAIRT libs, FastRPC, ADSP library path, firmware/stub/skel. |
| Runner build API mismatch | Matching QAIRT 2.45 headers API 2.34, không QIRP 2.21. |
| qnn-net-run pass, custom runner fail | Khác initialization/platform config C++ runner. |
| Camera đen | Test OpenCV độc lập, đúng camera index, process giữ camera. |
| Browser không mở | Gradio log :7860, sau đó adb forward. |
| Không có tiếng | Checkbox speech, browser audio permission, 3 hits, 10 s cooldown. |
| Box/depth sai vị trí | Letterbox undo padding, frame shape, center dot, RGB/BGR. |

## 14. Test, Git và deploy discipline

Windows tests:

~~~powershell
Set-Location D:\projects\summer-school-project\SS-edgeAI
$PY = "$PWD\.venv\Scripts\python.exe"
& $PY -m compileall -q src scripts
& $PY -m unittest discover -s scripts\test -p "test_*.py" -v
git diff --check
~~~

Mock tests chứng minh protocol/pipeline logic, không chứng minh NPU. AIBOX cần
smoke test và benchmark thực.

Luồng deploy an toàn:

~~~text
edit + local tests -> git diff/status -> commit có phạm vi -> push
       -> AIBOX git pull hoặc adb push -> build nếu native đổi
       -> validate -> benchmark -> demo
~~~

Không commit .venv, API token, logs, build tạm hoặc artifact test. Nếu đổi native
C++/headers thì build runner lại. Nếu chỉ đổi Python rules/UI thì restart
Gradio/Python process là đủ.

## 15. Lộ trình tự học

1. Đọc README.md, chạy demo đang có trước khi sửa.
2. Theo demo_app.py → pipeline.py để hiểu một camera frame.
3. Đọc yolo11.py và tests để hiểu letterbox, dequantization, NMS.
4. Đọc fusion.py; thử in center pixel raw depth từ ảnh tĩnh.
5. Đọc qnn_persistent_estimator.py, rồi main.cpp.
6. Đo AIBOX, phân biệt execute time, end-to-end latency, FPS và frame age.
7. Thử 392×392 theo plan, một biến mỗi lần.
8. Sau đó mới học context metadata và quantization.

## 16. Glossary

| Term | Nghĩa |
| --- | --- |
| Artifact | File output của build, ví dụ ONNX/context binary. |
| Context binary | QNN graph đã serialize cho runtime/backend. |
| Relative depth | Depth không có scale metre toàn cục. |
| Metric depth | Depth ước lượng theo metre; vẫn phải validate camera thật. |
| Calibration | Dùng mốc đo thực tế để fit/điều chỉnh. |
| Letterbox | Resize giữ tỉ lệ, pad vào input fixed size. |
| NMS | Loại box overlap trùng object. |
| IoU | Tỷ lệ giao/hợp hai box. |
| Warmup | Chạy trước để loại cache/startup khỏi benchmark. |
| p95 | 95% sample nhanh hơn hoặc bằng latency này. |

## 17. Điều không nên làm

- Không nhân relative depth với một số ngẫu nhiên rồi gọi là metre chính xác.
- Không overwrite context 518 đang chạy trước khi trial pass.
- Không mix QAIRT 2.45 runtime với QIRP API 2.21 header.
- Không kết luận quality raw depth từ colormap normalize theo frame.
- Không gọi body-frame heuristic là đánh giá cân nặng/sức khỏe.
- Không tin UI FPS là model FPS mà không có qnn_execute_ms.
- Không dùng system Python vô tình khi có .venv trên Windows.
- Không đưa token/.venv/log/artifact tạm vào Git.

## Tài liệu liên quan

- [README setup và demo](../README.md)
- [Kế hoạch thử input resolution nhỏ](depth_resolution_optimization_plan.md)
- [Kế hoạch tích hợp YOLO + voice](yolo_depth_speech_integration_plan.md)
- [QNN runner C++](../native/qnn_depth_runner/main.cpp)
- [Pipeline](../src/detection/pipeline.py)
