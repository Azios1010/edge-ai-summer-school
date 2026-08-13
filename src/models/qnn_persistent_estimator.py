import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from src.models.base import BaseEstimator


INPUT_SHAPE = (1, 518, 518, 3)
OUTPUT_SHAPE = (1, 1, 518, 518)
INPUT_BYTES = int(np.prod(INPUT_SHAPE)) * np.dtype(np.float32).itemsize
OUTPUT_BYTES = int(np.prod(OUTPUT_SHAPE)) * np.dtype(np.float32).itemsize


class PersistentQnnError(RuntimeError):
    """Raised when the persistent native QNN runner cannot serve inference."""


def default_runner_path() -> Path:
    configured = os.environ.get("SS_EDGEAI_QNN_RUNNER")
    if configured:
        return Path(configured)
    project_root = Path(__file__).resolve().parents[2]
    return project_root / "build" / "qnn_depth_runner" / "qnn_depth_runner"


class PersistentQnnTensorEstimator(BaseEstimator):
    """One long-lived QNN process using float32 IPC for one-input/one-output graphs.

    The native runner converts float32 IPC tensors to and from the QNN tensor
    datatype described by the context metadata. This keeps Python independent
    of activation quantization while preserving one loaded HTP context.
    """

    def __init__(
        self,
        context_bin_path: str,
        runner_path: str | os.PathLike[str] | None = None,
        *,
        qairt_root: str | None = None,
        startup_timeout_s: float = 60.0,
        inference_timeout_s: float = 10.0,
        profile: bool = False,
        runner_command: Sequence[str] | None = None,
        input_shape: tuple[int, ...] = INPUT_SHAPE,
        output_shape: tuple[int, ...] = OUTPUT_SHAPE,
        backend_name: str = "NPU (Persistent QNN HTP)",
        input_dtype=np.float32,
        output_dtype=np.float32,
        raw_io: bool = False,
    ):
        super().__init__()
        self.backend = "npu"
        self.active_backend = backend_name
        self.last_timing: dict[str, float | None] = {}
        self._context_path = Path(context_bin_path)
        self._input_shape = tuple(input_shape)
        self._output_shape = tuple(output_shape)
        self._input_dtype = np.dtype(input_dtype)
        self._output_dtype = np.dtype(output_dtype)
        self._raw_io = raw_io
        if not raw_io and (
            self._input_dtype != np.dtype(np.float32)
            or self._output_dtype != np.dtype(np.float32)
        ):
            raise ValueError("Non-float IPC dtypes require raw_io=True")
        self._input_bytes = int(np.prod(self._input_shape)) * self._input_dtype.itemsize
        self._output_bytes = int(np.prod(self._output_shape)) * self._output_dtype.itemsize
        self._inference_timeout_s = inference_timeout_s
        self._profile = profile
        self._closed = False
        self._predict_lock = threading.Lock()
        self._ready = threading.Event()
        self._stderr_lines: queue.Queue[str] = queue.Queue(maxsize=200)
        self._outputs: queue.Queue[bytes | BaseException] = queue.Queue(maxsize=2)
        self._qnn_timings: queue.Queue[float] = queue.Queue(maxsize=4)

        if not self._context_path.is_file():
            raise FileNotFoundError(f"QNN context binary not found: {self._context_path}")

        qairt = Path(qairt_root or os.environ.get("QAIRT_ROOT", "/opt/qairt-2.45"))
        target_lib = qairt / "lib" / "aarch64-oe-linux-gcc11.2"
        dsp_lib = qairt / "lib" / "hexagon-v73" / "unsigned"
        backend_lib = target_lib / "libQnnHtp.so"
        system_lib = target_lib / "libQnnSystem.so"

        if runner_command is None:
            runner = Path(runner_path) if runner_path else default_runner_path()
            if not runner.is_file():
                raise FileNotFoundError(
                    f"Persistent QNN runner not found: {runner}. "
                    "Build it with: bash scripts/build_qnn_runner.sh"
                )
            command = [
                str(runner),
                "--context",
                str(self._context_path),
                "--backend",
                str(backend_lib),
                "--system",
                str(system_lib),
            ]
            if profile:
                command.extend(["--verbose", "--report-every", "1"])
            if self._input_shape != INPUT_SHAPE or self._output_shape != OUTPUT_SHAPE:
                command.extend(
                    [
                        "--input-elements",
                        str(int(np.prod(self._input_shape))),
                        "--output-elements",
                        str(int(np.prod(self._output_shape))),
                    ]
                )
            if raw_io:
                command.append("--raw-io")
        else:
            command = list(runner_command)

        child_env = os.environ.copy()
        child_env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(target_lib), child_env.get("LD_LIBRARY_PATH", "")])
        )
        child_env["ADSP_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(dsp_lib), child_env.get("ADSP_LIBRARY_PATH", "")])
        )

        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                close_fds=True,
                env=child_env,
                start_new_session=(os.name != "nt"),
            )
        except OSError as exc:
            raise PersistentQnnError(f"Failed to start persistent QNN runner: {exc}") from exc

        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, name="qnn-stderr", daemon=True
        )
        self._stdout_thread = threading.Thread(
            target=self._drain_stdout, name="qnn-stdout", daemon=True
        )
        self._stderr_thread.start()
        self._stdout_thread.start()

        deadline = time.monotonic() + startup_timeout_s
        while not self._ready.wait(0.05):
            exit_code = self._process.poll()
            if exit_code is not None:
                detail = self._recent_stderr()
                self.close()
                raise PersistentQnnError(
                    f"Persistent QNN runner exited during initialization (code {exit_code}). "
                    f"stderr: {detail}"
                )
            if time.monotonic() >= deadline:
                detail = self._recent_stderr()
                self.close()
                raise PersistentQnnError(
                    f"Persistent QNN runner did not become ready within {startup_timeout_s:.1f}s. "
                    f"stderr: {detail}"
                )

        print("Persistent QNN HTP runner initialized")
        print("QAIRT: 2.45 | Backend: HTP | Context loaded once | Graph ready")

    def _drain_stderr(self) -> None:
        assert self._process.stderr is not None
        try:
            for raw_line in iter(self._process.stderr.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                if not line:
                    continue
                try:
                    self._stderr_lines.put_nowait(line)
                except queue.Full:
                    try:
                        self._stderr_lines.get_nowait()
                    except queue.Empty:
                        pass
                    self._stderr_lines.put_nowait(line)
                if "QNN_PERSISTENT_READY" in line:
                    self._ready.set()
                marker = "qnn_execute_ms="
                if marker in line:
                    try:
                        timing = float(line.split(marker, 1)[1].split()[0])
                        self._qnn_timings.put_nowait(timing)
                    except (ValueError, queue.Full):
                        pass
                print(f"[qnn-runner] {line}", file=sys.stderr, flush=True)
        except (OSError, ValueError):
            return

    @staticmethod
    def _read_exact(stream, size: int) -> bytes:
        data = bytearray(size)
        view = memoryview(data)
        offset = 0
        while offset < size:
            count = stream.readinto(view[offset:])
            if not count:
                raise EOFError(f"runner stdout closed after {offset}/{size} output bytes")
            offset += count
        return bytes(data)

    def _drain_stdout(self) -> None:
        assert self._process.stdout is not None
        while True:
            try:
                output = self._read_exact(self._process.stdout, self._output_bytes)
            except BaseException as exc:
                try:
                    self._outputs.put_nowait(exc)
                except queue.Full:
                    pass
                return
            try:
                self._outputs.put(output)
            except BaseException:
                return

    def _recent_stderr(self) -> str:
        lines: list[str] = []
        while True:
            try:
                lines.append(self._stderr_lines.get_nowait())
            except queue.Empty:
                break
        return " | ".join(lines[-10:]) or "<no stderr>"

    def _ensure_alive(self) -> None:
        if self._closed:
            raise PersistentQnnError("Persistent QNN estimator is closed")
        exit_code = self._process.poll()
        if exit_code is not None:
            raise PersistentQnnError(
                f"Persistent QNN runner exited unexpectedly (code {exit_code}). "
                f"stderr: {self._recent_stderr()}"
            )

    @staticmethod
    def _write_exact(stream, payload: memoryview) -> None:
        offset = 0
        while offset < len(payload):
            written = stream.write(payload[offset:])
            if not written:
                raise BrokenPipeError(f"runner stdin accepted {offset}/{len(payload)} bytes")
            offset += written
        stream.flush()

    def predict(self, input_tensor: np.ndarray) -> np.ndarray:
        if not isinstance(input_tensor, np.ndarray):
            raise TypeError("input_tensor must be a numpy.ndarray")
        if input_tensor.dtype != self._input_dtype:
            raise TypeError(
                f"input_tensor dtype must be {self._input_dtype}, got {input_tensor.dtype}"
            )
        if input_tensor.shape != self._input_shape:
            raise ValueError(
                f"input_tensor shape must be {self._input_shape}, got {input_tensor.shape}"
            )

        contiguous = np.ascontiguousarray(input_tensor)
        payload = memoryview(contiguous).cast("B")
        if len(payload) != self._input_bytes:
            raise ValueError(
                f"input tensor must contain {self._input_bytes} bytes, got {len(payload)}"
            )

        with self._predict_lock:
            self._ensure_alive()
            assert self._process.stdin is not None
            write_start = time.perf_counter()
            try:
                self._write_exact(self._process.stdin, payload)
            except (BrokenPipeError, OSError) as exc:
                self._ensure_alive()
                raise PersistentQnnError(f"Failed writing input to QNN runner: {exc}") from exc
            write_ms = (time.perf_counter() - write_start) * 1000.0

            read_start = time.perf_counter()
            try:
                result = self._outputs.get(timeout=self._inference_timeout_s)
            except queue.Empty as exc:
                self._ensure_alive()
                raise TimeoutError(
                    f"Timed out after {self._inference_timeout_s:.1f}s waiting for QNN output"
                ) from exc
            read_ms = (time.perf_counter() - read_start) * 1000.0

            if isinstance(result, BaseException):
                self._ensure_alive()
                raise PersistentQnnError(f"Failed reading QNN output: {result}") from result
            if len(result) != self._output_bytes:
                raise PersistentQnnError(
                    f"Invalid QNN output size: expected {self._output_bytes}, got {len(result)}"
                )

            qnn_ms = None
            if self._profile:
                try:
                    qnn_ms = self._qnn_timings.get(timeout=0.25)
                except queue.Empty:
                    pass
            ipc_read_ms = max(0.0, read_ms - qnn_ms) if qnn_ms is not None else None
            self.last_timing = {
                "ipc_write_ms": write_ms,
                "ipc_read_ms": ipc_read_ms,
                "inference_wait_ms": read_ms,
                "qnn_execute_ms": qnn_ms,
            }
            return np.frombuffer(result, dtype=self._output_dtype).copy().reshape(
                self._output_shape
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        process = getattr(self, "_process", None)
        if process is None:
            return
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2.0)
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class PersistentQnnDepthEstimator(PersistentQnnTensorEstimator):
    """Persistent QNN tensor estimator specialized for Depth Anything V2."""

    def __init__(self, context_bin_path: str, *args, **kwargs):
        kwargs.setdefault("input_shape", INPUT_SHAPE)
        kwargs.setdefault("output_shape", OUTPUT_SHAPE)
        kwargs.setdefault("backend_name", "NPU (Persistent QNN HTP)")
        super().__init__(context_bin_path, *args, **kwargs)
