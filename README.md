# EdgeDepth Prototype

Prototype for the EdgeDepth "Must Have" features. The project runs Depth Anything V2 Small on the HSPTEK AI Box QCS8550 and includes image inference, camera preview, benchmark, and a Gradio demo UI.

## What Is Included

- `src/`: Core pipeline, inference backends, UI, and utilities.
- `scripts/`: Model export and QNN compilation helpers.
- `models/`: ONNX and compiled model artifacts.
- `data/`: Input samples and generated outputs.

## Requirements

- Python 3.10+.
- Packages from `requirements.txt`.
- For device demo: `adb`, a working QNN/NPU runtime, and the on-device virtual environment at `/data/local/tmp/yolo-gradio-venv`.

## Setup

1. Install Python dependencies.

```bash
pip install -r requirements.txt
```

2. Export the ONNX model.

```bash
python scripts/export/export_onnx.py
```

3. Make sure the model file exists at `models/depth_anything_v2_small/model.onnx`.

## Run Locally

Start the Gradio demo on the host machine:

```bash
python -m src.ui.demo_app --backend cpu --port 7860
```

Use `--backend npu` only if the QNN/NPU runtime is available in the current environment.

## Run On The AI Box (NPU Mode)

### Bước 1: Khởi động ADB với quyền Root (Bắt buộc cho NPU FastRPC)

NPU Hexagon HTP yêu cầu quyền root để truy cập `/dev/adsprpc-smd`:

```powershell
.\platform-tools\adb.exe root
```

### Bước 2: Tạo thư mục & Push code + model lên AI Box

Tạo thư mục trên thiết bị:
```powershell
.\platform-tools\adb.exe shell "mkdir -p /tmp/depth_anything/src /tmp/depth_anything/models /tmp/depth_anything/scripts /tmp/depth_anything/data/input /tmp/depth_anything/data/output"
```

Push các thư mục mã nguồn và model:
```powershell
# 1. Push source code
.\platform-tools\adb.exe push src /tmp/depth_anything/src

# 2. Push scripts
.\platform-tools\adb.exe push scripts /tmp/depth_anything/scripts

# 3. Push compiled models (NPU context binary & ONNX)
.\platform-tools\adb.exe push models /tmp/depth_anything/models
```

### Bước 3: Forward Port để xem giao diện trên Máy tính

Forward port `7860` từ AI Box về PC:
```powershell
.\platform-tools\adb.exe forward tcp:7860 tcp:7860
```

### Bước 4: Chạy Demo App trên AI Box

Chạy ứng dụng Gradio với backend `npu`:
```powershell
.\platform-tools\adb.exe shell "export OPENCV_LOG_LEVEL=OFF; export PYTHONPATH=/tmp/depth_anything; /data/local/tmp/yolo-gradio-venv/bin/python /tmp/depth_anything/src/ui/demo_app.py --backend npu --port 7860"
```

### Bước 5: Mở Demo trên Trình duyệt

Mở trình duyệt web trên máy tính và truy cập:
```text
http://127.0.0.1:7860
```

## CLI Usage

The project also includes a CLI entrypoint for image, video, camera, and benchmark workflows:

```bash
python -m src.cli --help
```

Example:

```bash
python -m src.cli --input data/input/sample.jpg --backend cpu --output data/output/result.jpg
```

## Notes

- The default model path is configured in `src/core/config.py`.
- The Gradio app lives in `src/ui/demo_app.py`.
- Camera mode uses the device stream path defined in the app and is intended for the AI Box environment.

## Persistent QNN HTP Runner (QAIRT 2.45)

The preferred `--backend npu` path is a long-lived native process. It loads
`model.serialized.bin`, creates the HTP backend/device/context, and retrieves the
graph once. Python sends fixed-size float32 tensors over stdin/stdout; stdout is
binary-only and native logs go to stderr. The legacy per-frame `qnn-net-run`
backend remains an explicitly labelled fallback.

The runner validates the context metadata before inference:

- Input: `[1, 518, 518, 3]`, float32, 3,219,888 bytes.
- Output: `[1, 1, 518, 518]`, float32, 1,073,296 bytes.
- Exactly one graph, one input, and one output.

Build natively on the AIBOX:

```bash
cd /root/SS-edgeAI
QAIRT_ROOT=/opt/qairt-2.45 bash scripts/build_qnn_runner.sh
```

The AIBOX runtime installation contains shared libraries but not its matching
development headers. This runner must be compiled with the headers from QAIRT
2.45.0.260326 (QNN core API 2.34). The board's
`/opt/qcom/qirp-sdk/include` is API 2.21 and is intentionally rejected by the
build script because it does not match the loaded HTP interface.

After extracting only `include/QNN` from the matching QAIRT SDK, select it
without changing the runtime installation:

```bash
cd /root/SS-edgeAI
QAIRT_ROOT=/opt/qairt-2.45 \
QNN_INCLUDE_DIR=/root/qairt-2.45-sdk/include/QNN \
bash scripts/build_qnn_runner.sh
```

Run the existing camera command with native per-frame profiling enabled:

```bash
cd /root/SS-edgeAI
export LD_LIBRARY_PATH=/opt/qairt-2.45/lib/aarch64-oe-linux-gcc11.2:${LD_LIBRARY_PATH:-}
export ADSP_LIBRARY_PATH=/opt/qairt-2.45/lib/hexagon-v73/unsigned
/data/local/tmp/yolo-gradio-venv/bin/python -m src.cli \
  --camera 2 \
  --backend npu \
  --profile \
  --output data/output/camera_npu.mp4
```

Compare one deterministic tensor against the legacy `qnn-net-run` path:

```bash
cd /root/SS-edgeAI
/data/local/tmp/yolo-gradio-venv/bin/python -m scripts.validate_qnn_persistent
```

Exercise 50 inferences in one native process:

```bash
cd /root/SS-edgeAI
/data/local/tmp/yolo-gradio-venv/bin/python -m scripts.benchmark_qnn_persistent \
  --warmup 2 --runs 50 --profile
```

Startup proof is emitted on stderr and includes:

```text
Context loaded once: ...
HTP performance profile: sustained_high_performance ...
QNN_PERSISTENT_READY backend=HTP ... context_loads=1
```

Shutdown prints the number of graph executions and the average native execute
time. A normal profiled frame reports preprocess, IPC write/read, native QNN
execute, postprocess, total latency, FPS, capture age, and discarded camera
frames. If persistent initialization and every other NPU backend fail, an
explicit NPU request raises an error; it does not silently run on CPU.

## YOLO11n Indoor Detection + Relative Depth

The Gradio demo can also load the bundled YOLO11n W8A16 QNN context and run it
alongside Depth Anything V2. Both HTP contexts remain loaded in persistent
native processes. The shared runner supports float32 IPC for Depth and native
`uint16` IPC for the quantized YOLO context, avoiding per-element conversion in
the C++ process.

The default detector keeps these common indoor COCO classes:

```text
person, chair, dining table, couch, bed, tv, laptop, cell phone,
bottle, cup, book, clock, vase, refrigerator, microwave, oven, sink
```

Each accepted box is mapped back through the YOLO letterbox transform. Its
center pixel is then sampled from the resized raw Depth Anything output. Labels
shown as `d=...` are relative depth values, not meters.

Build the updated generic persistent runner on the AIBOX:

```bash
cd /root/SS-edgeAI
QAIRT_ROOT=/opt/qairt-2.45 \
QNN_INCLUDE_DIR=/root/qairt-2.45-sdk/include/QNN \
bash scripts/build_qnn_runner.sh
```

Validate three executions of both persistent contexts on one camera frame:

```bash
cd /root/SS-edgeAI
/data/local/tmp/yolo-gradio-venv/bin/python -m scripts.validate_depth_yolo \
  --camera 2 \
  --confidence 0.45 \
  --warmup 4 \
  --runs 30 \
  --detection-interval 3
```

The validation image is written to:

```text
data/output/depth_yolo_validation.jpg
```

Start the combined Gradio UI:

```bash
cd /root/SS-edgeAI
/data/local/tmp/yolo-gradio-venv/bin/python -u -m src.ui.demo_app \
  --backend npu \
  --camera 2 \
  --port 7860
```

Forward the UI from Windows PowerShell:

```powershell
.\platform-tools\adb.exe forward tcp:17860 tcp:7860
```

Open `http://127.0.0.1:17860`, then select the desired options and press
**Start AI Box Camera Stream**.

- YOLO detection is enabled by default.
- Browser speech is opt-in and uses the browser's Vietnamese speech synthesis;
  it does not block inference.
- Tracking requires repeated observations and applies a cooldown so an object
  is not announced on every frame.
- Live mode prioritizes every Depth frame and runs YOLO in a latest-result
  worker every three frames. The UI reuses the most recent boxes rather than
  blocking every frame on both HTP graphs.
- Body-build estimation is opt-in, conservative, and normally returns
  `unknown` for clipped, seated, small, or unsuitable person boxes. It is only
  an appearance estimate and must not be interpreted as BMI, weight, obesity,
  or a medical assessment.

Measured on the current AIBOX camera pipeline (30 runs after warmup):

```text
Previous sequential Depth + YOLO: 8.4-9.4 FPS
Same-frame parallel execution: 10.57 FPS
Latest-result scheduling, interval 2: 11.29 FPS
Latest-result scheduling, interval 3: 11.60 FPS
```

The exact number varies with the scene, camera exposure, logging, and HTP
scheduling. YOLO HTP execution is approximately 5.5 ms when it does not wait
behind the Depth graph.
