# Depth Anything V2 Resolution Optimization Plan

> Status: planned. This document does not replace the deployed `518x518`
> artifact and does not authorize overwriting it.

## 1. Goal

Measure the current QNN Depth Anything V2 Small artifact on the QCS8550/AIBOX
and test a smaller, fixed-resolution artifact. The first candidate is
`392x392` because it is divisible by the model's patch-size multiple of 14 and
reduces the pixel count by about 43% compared with `518x518`.

The objective is lower latency while keeping indoor depth maps visibly useful
for object-distance overlays. This is an optimization experiment, not a claim
that the relative-depth model produces metric metres.

## 2. Guardrails

- Preserve the existing production artifact:
  `models/depth_anything_v2_small/model_qnn/model.serialized.bin`.
- Create each experiment in a new directory; never overwrite the 518 artifact.
- Use matching QAIRT 2.45 tools to create and run an artifact for the AIBOX.
- Keep preprocessing explicit and identical across PyTorch, ONNX, and QNN.
- Do not introduce a fixed relative-depth-to-metres multiplier.
- Change the demo's active context only after quality and performance gates pass.
- Quantization is a separate phase; do not combine it with the first
  resolution experiment, otherwise a regression has two possible causes.

## 3. Known baseline and success criteria

The earlier AIBOX run recorded:

| Measurement | Existing 518 artifact |
| --- | ---: |
| QNN execute time | about 57.9 ms |
| End-to-end depth latency | about 74.9 ms |
| End-to-end depth FPS | about 13.35 |

These are historical reference values. A fresh baseline must be collected
with the same benchmark command and device state before comparing variants.

The 392 trial passes only if all of the following hold:

1. QNN context loads once and executes on the HTP backend without fallback.
2. It is faster than the new 518 baseline by a meaningful amount (target:
   at least 20% lower median `qnn_execute_ms`).
3. Depth order remains sensible for indoor objects: nearby objects retain a
   stronger relative-depth response than the background in recorded test
   frames.
4. The visual depth map has no obvious checkerboard, all-zero, NaN, transpose,
   color-order, or aspect-ratio failure.
5. The YOLO box-center depth fusion still uses the correct frame coordinates.

## 4. Required access before execution

The Windows machine must see the AIBOX over ADB:

```powershell
$ADB = "D:\platform-tools-latest-windows\platform-tools\adb.exe"
& $ADB devices
```

Expected state:

```text
<serial>    device
```

If ADB is empty, connect the USB device first. ADB-over-Wi-Fi is optional and
only works when the AIBOX has explicitly enabled its TCP ADB port. SSH access
alone is insufficient for the PowerShell deployment steps below.

The local QAIRT converter also has to start successfully. It must be run with
the Python version and DLL environment supported by the installed QAIRT 2.45
SDK; do not substitute the system Python silently.

## 5. Experiment matrix

| Variant | Input | Purpose | Expected trade-off |
| --- | --- | --- | --- |
| Baseline | `518x518` | Establish current performance and output | Current quality and latency |
| Trial A | `392x392` | First resolution reduction | Better latency; modest loss of fine edges |
| Trial B, only if needed | `364x364` | More aggressive reduction | More FPS; greater small-object/detail loss |
| Quantized trial, later | Chosen resolution | Measure quantization independently | Possible speed/memory gain; possible depth regression |

Do not test more than one variable in a single artifact build.

## 6. Build procedure for the 392 trial

1. Export a new ONNX model to:

   ```text
   models/depth_anything_v2_small_392/model.onnx
   ```

   The export must use a fixed `1x3x392x392` model input. It must not use the
   previous random trace tensor as an inference preprocessing substitute.

2. Reproduce the Hugging Face image processor exactly at runtime:

   - BGR camera frame to RGB;
   - resize policy chosen for the model and tested consistently;
   - `/255` rescale;
   - ImageNet mean/std normalization;
   - correct NCHW/NHWC layout conversion.

   If normalization and layout are put inside the exported graph, the AIBOX
   input contract must explicitly state that it receives RGB `[0, 1]` NHWC.
   Otherwise the Python preprocessing code must perform them identically.

3. Run ONNX Runtime locally on fixed recorded indoor frames and save reference
   output arrays and rendered depth maps. Compare them against PyTorch before
   compiling QNN.

4. Convert the ONNX model and generate an AIBOX-compatible HTP context in:

   ```text
   models/depth_anything_v2_small_392/model_qnn/model.serialized.bin
   ```

   Record input/output tensor names, layouts, data types, scales, and QAIRT
   version. The native runner currently has fixed 518 tensor shapes, so create
   a shape-configurable trial runner or use `qnn-net-run` first; do not point
   the current demo at the new context until its tensor contract is supported.

5. Transfer the trial directory through the connected ADB session. Verify the
   SHA-256 checksum on Windows and AIBOX before benchmarking.

## 7. AIBOX benchmark protocol

Run the same workload for the baseline and trial:

1. Use QAIRT 2.45 HTP libraries and `ADSP_LIBRARY_PATH` already validated for
   the current runner.
2. Warm up at least 10 frames.
3. Record at least 50 inference runs with stable power/performance profile.
4. Capture both native `qnn_execute_ms` and Python end-to-end time.
5. Log HTP backend initialization and confirm one context initialization.
6. Save the test input, logs, output arrays, and a rendered comparison image.

Report:

| Variant | Input | QNN mean / median / p95 | End-to-end mean | FPS | Context loads | Quality decision |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 518 | | | | | |
| Trial A | 392 | | | | | |

## 8. Integration decision

If Trial A passes, make the depth estimator input/output shape configurable and
add a deliberate model-selection setting. Keep the default at 518 until the
392 context has passed AIBOX validation. The UI must display which context is
active so benchmark results cannot be confused.

If Trial A fails quality validation, retain 518 and stop. Do not hide the
failure with a depth-to-metres multiplier or by comparing only colorized maps.

## 9. Quantization phase (only after resolution selection)

First inspect the chosen QNN context tensor metadata. The float32 IPC protocol
does not prove that the QNN graph is float32; the native runner can convert
between float32 IPC and quantized QNN tensors.

If the context is not already using an acceptable quantized representation,
create a separate calibrated quantization experiment using representative
indoor camera frames. Re-run all quality checks, remeasure latency, and redo
any optional local distance calibration because raw relative-depth values may
shift.

## 10. Current blockers

As of 2026-08-13:

- `adb devices` on the Windows machine returns no connected device.
- ADB connection to `172.18.50.38:5555` times out; TCP ADB is not available.
- The installed local QAIRT converter does not currently load its
  `libPyIrGraph` binding from the Python 3.12 venv. Resolve the SDK-supported
  Python/DLL environment before converting the 392 ONNX model.

No AIBOX benchmark or artifact replacement should be claimed until these
blockers are cleared.
