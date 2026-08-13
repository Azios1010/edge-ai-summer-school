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

On embedded Linux, the runner initializes FastRPC once through
`/usr/lib/libcdsprpc.so` before creating the HTP device. Set
`SS_EDGEAI_RPCMEM_LIBRARY` only if the board provides that library elsewhere.

Build natively on the AIBOX:

```bash
cd /root/SS-edgeAI
QAIRT_ROOT=/opt/qairt-2.45 bash scripts/build_qnn_runner.sh
```

The AIBOX runtime installation may contain only shared libraries under
`/opt/qairt-2.45`, while the development headers are supplied by the board's
QIRP SDK. The build script detects `/opt/qcom/qirp-sdk/include` automatically.
To select it explicitly without changing either installation:

```bash
cd /root/SS-edgeAI
QAIRT_ROOT=/opt/qairt-2.45 \
QNN_INCLUDE_DIR=/opt/qcom/qirp-sdk/include \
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
