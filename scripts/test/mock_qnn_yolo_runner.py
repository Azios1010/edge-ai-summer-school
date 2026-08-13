"""Binary-pipe mock for the persistent YOLO11n estimator tests."""

import sys

import numpy as np


INPUT_ELEMENTS = 1 * 640 * 640 * 3
OUTPUT_SHAPE = (1, 84, 8400)
OUTPUT_SCALE = 0.00968047697097063


def read_exact(size: int) -> bytes | None:
    data = bytearray()
    while len(data) < size:
        chunk = sys.stdin.buffer.read(size - len(data))
        if not chunk:
            return None if not data else bytes(data)
        data.extend(chunk)
    return bytes(data)


def main() -> None:
    print("QNN_PERSISTENT_READY backend=MOCK_YOLO context_loads=1", file=sys.stderr, flush=True)
    count = 0
    while True:
        payload = read_exact(INPUT_ELEMENTS * np.dtype(np.uint16).itemsize)
        if payload is None:
            break
        if len(payload) != INPUT_ELEMENTS * np.dtype(np.uint16).itemsize:
            raise RuntimeError("short mock YOLO input")
        output = np.zeros(OUTPUT_SHAPE, dtype=np.uint16)
        output[0, :4, 0] = np.rint(
            np.array([320, 320, 200, 300]) / OUTPUT_SCALE
        ).astype(np.uint16)
        output[0, 4, 0] = np.uint16(round(0.90 / OUTPUT_SCALE))
        sys.stdout.buffer.write(output.tobytes())
        sys.stdout.buffer.flush()
        count += 1
    print(f"QNN_PERSISTENT_SHUTDOWN executions={count}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
