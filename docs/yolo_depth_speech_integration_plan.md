# YOLO11n + Depth Anything V2 + Voice Integration Plan

> Implementation status (2026-08-13): the correctness-first sequential version
> is implemented. It includes persistent QNN YOLO11n W8A16 inference, indoor
> class filtering, class-aware NMS, center-pixel relative depth, overlay,
> lightweight tracking, conservative opt-in body-build labels, and opt-in
> browser speech. The first performance pass is also implemented: native
> `uint16` YOLO IPC, indoor-channel-only decode, and latest-result scheduling
> that runs YOLO every three frames without blocking every Depth/UI update.
> Deeper zero-copy and model-level optimization remain future work.

## 1. Objective

Extend the current persistent QNN Depth Anything V2 pipeline on the Qualcomm
QCS8550/AIBOX-8550 with:

- YOLO11n object detection for common indoor objects.
- Bounding boxes rendered on top of the existing depth-map output.
- A depth value for each detected object, sampled at the center of its box.
- Optional human body-build description with conservative confidence handling.
- Optional Vietnamese voice announcements through the browser or AIBOX speaker.
- A later optimization phase focused on throughput, latency, and stable real-time
  behavior.

This document is a plan only. It does not authorize model export, compilation,
dependency installation, or changes on the AIBOX.

## 2. Current baseline

- Device: Qualcomm QCS8550 / AIBOX-8550.
- Runtime: QAIRT 2.45, QNN core API 2.34, HTP backend.
- Depth model: Depth Anything V2 Small, input `1x518x518x3`.
- Execution mode: persistent native C++ QNN runner; context is loaded once.
- Measured native depth execution: approximately 57.9 ms per frame.
- Measured end-to-end depth latency: approximately 74.9 ms, or 13.35 FPS.
- UI: Gradio camera demo, with the AIBOX providing inference and the Windows PC
  displaying the forwarded web interface.

These numbers are the performance baseline. Every later stage must be measured
against them.

## 3. Terminology and assumptions

- The requested detector is interpreted as **YOLO11n**, not YOLOv1n.
- The initial detector uses COCO class names. Relevant indoor classes include
  `person`, `chair`, `dining table`, `couch`, `bed`, `tv`, `bottle`, `cup`,
  `laptop`, and `cell phone`.
- In COCO, the table class is named `dining table`, not simply `table`.
- Depth Anything V2 produces relative depth unless an explicit metric-depth
  calibration is added. The UI must therefore label the value as relative depth
  rather than meters.
- The first implementation follows the requested center-pixel sampling rule.
  A more robust statistic may be added later without silently replacing the
  center-pixel result.

## 4. Target output

For every accepted YOLO detection:

1. Map its bounding box from the YOLO input coordinate system back to the
   original camera frame.
2. Map the box center into the `518x518` depth-map coordinate system.
3. Clamp the center coordinates to valid depth-map bounds.
4. Read the depth value at that exact pixel.
5. Render the mapped box on the colorized depth map.
6. Render a label such as:

```text
person 0.91 | relative depth: 0.63
chair 0.84 | relative depth: 0.48
```

The visual output remains the current colorized depth map, enhanced with YOLO
boxes, class names, detection confidence, and center-pixel depth.

## 5. Proposed runtime architecture

```text
Camera capture thread
        |
        +--> latest-frame buffer ----------------------------+
        |                                                    |
        +--> Depth preprocessing --> persistent QNN Depth ---+
        |                                                    |
        +--> YOLO preprocessing  --> persistent QNN YOLO ----+--> result fusion
                                                               --> overlay
                                                               --> Gradio
                                                               --> event engine
                                                               --> TTS queue
```

Key rules:

- Capture never waits for inference; consumers use the newest available frame.
- Depth and YOLO contexts are initialized once, never once per frame.
- Each result carries a frame ID and timestamp.
- Fusion accepts only results within a configured maximum age.
- UI rendering and speech never block camera capture or QNN execution.
- Old frames and stale speech messages are discarded rather than accumulated.

Initially, YOLO should use a separate persistent runner/service so detection can
be developed and validated independently. Combining both QNN contexts into one
native process is a later optimization, only if measurement shows a benefit.

## 6. Phased implementation

### Phase 0: Freeze and measure the baseline

- Record the current Git commit, QAIRT version, model artifact hashes, camera
  resolution, and benchmark command.
- Run the existing persistent-depth validation and benchmark.
- Save native QNN execution time, preprocessing, IPC, postprocessing, total
  latency, FPS, memory, and dropped-frame counts.
- Confirm the current Gradio depth-only output remains correct.

Exit criteria:

- Reproducible depth-only result on the AIBOX.
- Reproducible baseline near the current 13.35 FPS measurement.

### Phase 1: Prepare YOLO11n for QNN

- Start with YOLO11n detection at `640x640`.
- Select only the configured indoor classes after inference.
- Export/compile through the Qualcomm-supported workflow for QCS8550.
- Prefer a QNN context binary compatible with the AIBOX QAIRT runtime.
- Validate FP16 first. Evaluate W8A8 only after an accuracy baseline exists.
- Record input/output tensor names, layouts, data types, quantization metadata,
  preprocessing, decoding, and NMS requirements.
- Run YOLO alone on deterministic test images before camera integration.

Exit criteria:

- YOLO context loads once and repeatedly executes on HTP.
- Output decoding and NMS match a trusted reference within defined tolerances.
- Common indoor objects are rendered correctly on static images.

### Phase 2: Add persistent YOLO inference

- Implement a YOLO estimator interface compatible with the current project
  structure.
- Add a persistent native QNN execution path; do not invoke `qnn-net-run` per
  frame.
- Preallocate input/output buffers.
- Keep native stdout binary-only and send diagnostics to stderr, following the
  existing depth-runner contract.
- Add unit tests using a mock runner and deterministic outputs.
- Add an independent YOLO benchmark command.

Exit criteria:

- Exactly one YOLO context initialization per process.
- Multiple executions complete without process restart or memory growth.
- Errors are explicit; an NPU request must not silently fall back to CPU.

### Phase 3: Fuse detection and depth

- Use a shared frame ID for camera, depth, and detection results.
- Correctly undo YOLO letterboxing before mapping boxes to camera coordinates.
- Map box centers to the depth-map coordinates.
- Sample the requested center pixel and retain the raw relative-depth value.
- Overlay only enabled classes above a configurable confidence threshold.
- Add configuration for class allow-list, confidence, result age, box colors,
  and label visibility.
- Display separate timing values for depth, YOLO, fusion, rendering, and total
  end-to-end latency.

Exit criteria:

- Boxes align with objects in both landscape and resized camera frames.
- Center coordinates never index outside the depth map.
- The displayed value exactly matches the selected depth pixel.
- Depth-only mode remains available as a regression/debug option.

### Phase 4: Improve object-depth robustness

Center-pixel depth is simple but can land on a hole, background region, or an
occluding object. Keep it as the specified first method, then optionally add:

- A small median window around the center.
- Median depth inside an eroded central region of the box.
- Foreground depth from an instance mask when segmentation is available.
- Temporal smoothing per tracked object.

Expose the selected method in diagnostics. Do not present relative-depth values
as meters. Metric distance requires a separate calibrated mapping and validation
against measured distances.

Exit criteria:

- Center-pixel mode remains testable.
- Any robust mode is explicitly named and compared with center-pixel mode.

### Phase 5: Add tracking and event generation

- Assign a stable track ID to each person/object across frames.
- Confirm a detection for several consecutive observations before announcing it.
- Generate events only for a new track or a meaningful state change.
- Add per-track cooldown and global speech rate limits.
- Discard expired events.

Example event payload:

```text
track_id: 12
class: person
confidence: 0.91
relative_depth: 0.63
zone: near
timestamp: ...
```

Exit criteria:

- A stationary object does not create repeated announcements every frame.
- Short false detections do not trigger speech.

### Phase 6: Optional body-build description

YOLO11n detection alone cannot reliably classify body build. This feature needs
additional visual evidence and must be treated as a coarse appearance estimate,
not a health assessment.

Preferred technical path:

1. Use YOLO11n to locate a person.
2. Require a sufficiently large, mostly visible person crop.
3. Add pose keypoints and preferably a person segmentation mask.
4. Normalize geometric ratios for pose, scale, and camera perspective.
5. Aggregate evidence across multiple frames.
6. Return `unknown` whenever confidence or visibility is insufficient.

Permitted user-facing categories:

- `slender build` / `dáng mảnh`
- `medium build` / `dáng trung bình`
- `broad build` / `dáng rộng`
- `unknown` / `không đủ độ tin cậy`

Constraints:

- Do not infer BMI, body weight, obesity, illness, or nutrition status.
- Do not use insulting or judgmental language.
- Clothing, pose, occlusion, perspective, age, and camera distortion can make the
  estimate unreliable.
- Make the feature opt-in and independently disableable.
- Do not announce body-build descriptions publicly without a clear, consented
  use case.
- A custom classifier requires a documented dataset, validation by subgroup,
  and measurable abstention/error criteria before deployment.

Exit criteria:

- The feature abstains under occlusion, poor pose, small person size, or low
  confidence.
- Results are stable across several consecutive frames.
- The UI identifies the result as an appearance estimate, not a medical fact.

### Phase 7: Add voice output

Support two output modes:

1. Browser audio for quick Gradio demonstration.
2. Offline AIBOX TTS through its local audio stack for standalone deployment.

The speech subsystem must run in a separate worker with a bounded queue. It must
never block inference or UI rendering.

Example neutral messages:

```text
Phát hiện một người ở vùng gần.
Phát hiện một chiếc ghế ở phía trước.
Phát hiện một người có dáng mảnh; độ tin cậy thấp.
```

Controls:

- Enable/disable speech.
- Enable/disable body-build wording separately.
- Minimum detection confidence.
- Confirmation frame count.
- Per-track cooldown, initially 5-15 seconds.
- Maximum queued messages.
- Volume and output device.

Exit criteria:

- No overlapping speech.
- No repeated announcement on every frame.
- Muting speech has no effect on detection or FPS.
- Loss of the audio device does not terminate inference.

### Phase 8: Performance optimization

Optimize only after correctness and per-stage profiling are available.

Priority order:

1. Decouple capture, depth, YOLO, rendering, and speech with bounded latest-value
   queues.
2. Run YOLO and depth at independently configurable rates.
3. Reuse preprocessing results when layouts and normalization allow it.
4. Preallocate arrays and native buffers; eliminate avoidable image copies.
5. Reduce UI update frequency independently of capture/inference frequency.
6. Evaluate W8A8 YOLO against FP16 accuracy and latency.
7. Evaluate lower detector input resolution if small-object recall remains
   acceptable.
8. Move decode/NMS or overlay work out of Python only when profiling proves it
   is a bottleneck.
9. Evaluate one multi-context native process versus separate persistent
   processes.
10. Investigate DMA-BUF/zero-copy paths only after the simpler pipeline is
    stable and measured.

The camera can remain responsive at a higher display rate while depth and YOLO
results update at their own rates. Report capture FPS, display FPS, depth FPS,
YOLO FPS, and synchronized-result FPS separately; do not claim a single FPS that
mixes these meanings.

Exit criteria:

- No unbounded queue growth.
- Stable operation for a sustained camera test.
- No repeated QNN context initialization.
- Per-stage latency and dropped/stale-frame counts are visible.
- Detection/depth accuracy remains within the agreed tolerance.

## 7. Configuration to expose

Suggested configuration fields:

```text
detection.enabled
detection.model_path
detection.input_size
detection.confidence_threshold
detection.iou_threshold
detection.allowed_classes
detection.frame_interval
depth.sample_method
depth.sample_window
fusion.max_result_age_ms
tracking.enabled
tracking.confirmation_frames
speech.enabled
speech.body_build_enabled
speech.cooldown_seconds
speech.queue_size
speech.output_device
body_build.enabled
body_build.minimum_person_pixels
body_build.minimum_confidence
body_build.temporal_window
```

Defaults should keep body-build descriptions and speech disabled until the
operator deliberately enables them.

## 8. Testing strategy

### Unit tests

- Letterbox and inverse-coordinate mapping.
- Bounding-box center calculation and coordinate clamping.
- Exact center-pixel depth lookup.
- Class filtering and label formatting.
- Tracking cooldown and duplicate-event suppression.
- Speech queue bounds and failure handling.
- Body-build abstention rules.

### Integration tests

- Static image: compare YOLO decode/NMS with a reference implementation.
- Recorded video: deterministic boxes, tracks, depth samples, and events.
- Live camera: person, chair, and table at different positions and ranges.
- AIBOX: verify both QNN contexts are persistent and execute on HTP.
- UI: verify bounding-box alignment after resizing and browser transport.
- Audio: disconnect/reconnect the speaker without stopping inference.

### Performance tests

- Depth only.
- YOLO only.
- Depth + YOLO sequential.
- Depth + YOLO asynchronously scheduled.
- Full pipeline without speech.
- Full pipeline with speech enabled.
- Long-duration run for memory, temperature, throttling, and queue stability.

## 9. Deliverables

- Qualcomm-compatible YOLO11n QNN artifact and provenance metadata.
- Persistent YOLO runner/estimator and tests.
- Detection/depth fusion module.
- Gradio controls and combined depth-map overlay.
- Tracking and event-generation module.
- Optional body-build analysis module with abstention behavior.
- Non-blocking browser/AIBOX speech service.
- Benchmark report comparing every implementation phase with the depth-only
  baseline.
- Deployment and validation instructions for the AIBOX.

## 10. Recommended execution order

1. Preserve and benchmark the current depth-only system.
2. Compile and validate YOLO11n independently.
3. Add persistent YOLO execution.
4. Fuse bounding boxes with center-pixel relative depth.
5. Add tracking and event throttling.
6. Add voice output for neutral object/distance announcements.
7. Prototype body-build estimation as an optional, conservative feature.
8. Profile the complete system and optimize measured bottlenecks.

The first production milestone should be reliable indoor-object detection with
relative-depth labels. Body-build description and speech are separate optional
milestones and must not delay validation of the core detection/depth pipeline.
