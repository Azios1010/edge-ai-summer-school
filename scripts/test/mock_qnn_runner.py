"""Deterministic fixed-size runner used to test the persistent pipe protocol."""

import argparse
import sys
import time

import numpy as np


INPUT_BYTES = 1 * 518 * 518 * 3 * 4


def read_exact(size: int) -> bytes | None:
    data = bytearray(size)
    view = memoryview(data)
    offset = 0
    while offset < size:
        count = sys.stdin.buffer.readinto(view[offset:])
        if not count:
            if offset == 0:
                return None
            raise EOFError(f"short mock input: {offset}/{size}")
        offset += count
    return bytes(data)


def write_exact(payload: memoryview) -> None:
    offset = 0
    while offset < len(payload):
        written = sys.stdout.buffer.write(payload[offset:])
        if not written:
            raise BrokenPipeError(f"short mock output: {offset}/{len(payload)}")
        offset += written
    sys.stdout.buffer.flush()


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--verbose", action="store_true")
    args, _ = parser.parse_known_args()
    print("QNN_PERSISTENT_READY backend=MOCK context_loads=1", file=sys.stderr, flush=True)
    frame = 0
    while True:
        payload = read_exact(INPUT_BYTES)
        if payload is None:
            break
        start = time.perf_counter()
        image = np.frombuffer(payload, dtype=np.float32).reshape(1, 518, 518, 3)
        depth = np.ascontiguousarray(image[..., 0]).reshape(1, 1, 518, 518)
        frame += 1
        if args.verbose:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            print(
                f"QNN_EXECUTE frame={frame} qnn_execute_ms={elapsed_ms:.3f}",
                file=sys.stderr,
                flush=True,
            )
        write_exact(memoryview(depth).cast("B"))
    print(f"QNN_PERSISTENT_SHUTDOWN executions={frame}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
