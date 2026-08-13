# YOLO11n QNN artifact

`model_qnn/yolo11n-w8a16.serialized.bin` is the W8A16 QNN context used by the
persistent YOLO11n detector on the QCS8550 AIBOX.

- SHA-256: `f7b2c8dff2bd3762a4a6801afa4c238ce88777155a68a6196429231b59ee4c48`
- Graph: `yolo11n`
- Input: `images`, `QNN_DATATYPE_UFIXED_POINT_16`, `[1,640,640,3]`
- Input scale/offset: `0.000015229219570755959`, `0`
- Output: `output0`, `QNN_DATATYPE_UFIXED_POINT_16`, `[1,84,8400]`
- Output scale/offset: `0.00968047697097063`, `0`
- Python/native IPC: native `uint16` (`--raw-io`). A lookup table quantizes the
  8-bit RGB input directly, and postprocessing converts only the four box
  channels plus enabled indoor-class score channels.

The artifact was copied from the existing AIBOX installation at:

```text
/data/local/tmp/yolo11n/context-output/yolo11n-w8a16.serialized.bin.bin
```

The model predicts standard COCO classes. The application filters the results
to a configurable indoor subset and performs class-aware NMS in Python.
