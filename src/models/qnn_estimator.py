import os
import numpy as np
import subprocess
import shutil
import uuid
from src.models.base import BaseEstimator

class QnnDepthEstimator(BaseEstimator):
    def __init__(self, model_file_path: str):
        super().__init__()
        self.model_file_path = model_file_path
        self.active_backend = "NPU (QNN CLI)"
        self.backend = "npu"
        self.is_dlc = self.model_file_path.endswith(".dlc")
        
        # Enforce exact QAIRT 2.45 matching toolchain and libraries
        self.qnn_net_run = "/opt/qairt-2.45/bin/aarch64-oe-linux-gcc11.2/qnn-net-run"
        self.htp_backend = "/opt/qairt-2.45/lib/aarch64-oe-linux-gcc11.2/libQnnHtp.so"

        if not os.path.isfile(self.model_file_path):
            raise FileNotFoundError(f"QNN model not found: {self.model_file_path}")
        if not os.path.isfile(self.qnn_net_run):
            raise FileNotFoundError(f"qnn-net-run not found: {self.qnn_net_run}")
        if not os.path.isfile(self.htp_backend):
            raise FileNotFoundError(f"QNN HTP backend not found: {self.htp_backend}")
        
        # Prefer /dev/shm (RAM-backed) over /tmp to avoid disk I/O
        shm_base = "/dev/shm"
        if os.path.isdir(shm_base) and os.access(shm_base, os.W_OK):
            base_dir = shm_base
        else:
            base_dir = "/tmp"
        
        self.tmp_dir = os.path.join(base_dir, f"qnn_infer_{uuid.uuid4().hex[:8]}")
        os.makedirs(self.tmp_dir, exist_ok=True)
        self.input_bin = os.path.join(self.tmp_dir, "input.raw")
        self.input_list = os.path.join(self.tmp_dir, "input.txt")
        self.output_dir = os.path.join(self.tmp_dir, "output")
        os.makedirs(self.output_dir, exist_ok=True)
        
        with open(self.input_list, "w") as f:
            f.write(self.input_bin + "\n")
        
        # Cache env dict once instead of rebuilding per frame
        self._env = os.environ.copy()
        self._env["LD_LIBRARY_PATH"] = f"/opt/qairt-2.45/lib/aarch64-oe-linux-gcc11.2:{self._env.get('LD_LIBRARY_PATH', '')}"
        self._env["ADSP_LIBRARY_PATH"] = "/opt/qairt-2.45/lib/hexagon-v73/unsigned"
        
        # Build command once
        self._cmd = [
            self.qnn_net_run,
            "--backend", self.htp_backend,
            "--input_list", self.input_list,
            "--output_dir", self.output_dir,
            "--perf_profile", "high_performance"
        ]
        if self.is_dlc:
            self._cmd.extend(["--dlc_path", self.model_file_path])
        else:
            self._cmd.extend(["--retrieve_context", self.model_file_path])
        
        # Cached after first successful predict
        self._output_path = None
        
        print(f"Initialized QNN CLI Estimator with model: {self.model_file_path}")
        print(f"  I/O dir: {self.tmp_dir}")

    def predict(self, input_tensor: np.ndarray) -> np.ndarray:
        input_tensor.astype(np.float32).tofile(self.input_bin)
        
        # Clean previous output to avoid stale reads
        result_dir = os.path.join(self.output_dir, "Result_0")
        if self._output_path and os.path.exists(self._output_path):
            os.remove(self._output_path)
        
        res = subprocess.run(
            self._cmd, env=self._env,
            capture_output=True, text=True,
            close_fds=True
        )
        if res.returncode != 0:
            print("QNN NET RUN STDOUT:", res.stdout)
            print("QNN NET RUN STDERR:", res.stderr)
            res.check_returncode()
        
        # Cache output filename after first successful run
        if self._output_path is None:
            output_files = [f for f in os.listdir(result_dir) if f.endswith(".raw")]
            if not output_files:
                raise RuntimeError("qnn-net-run did not produce any output raw file")
            self._output_path = os.path.join(result_dir, output_files[0])
        
        raw_depth = np.fromfile(self._output_path, dtype=np.float32).reshape(1, 1, 518, 518)
        return raw_depth

    def __del__(self):
        if hasattr(self, 'tmp_dir') and os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
