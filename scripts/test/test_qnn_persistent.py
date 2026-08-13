import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.qnn_persistent_estimator import (
    INPUT_SHAPE,
    PersistentQnnDepthEstimator,
)


CONTEXT = PROJECT_ROOT / "models" / "depth_anything_v2_small" / "model_qnn" / "model.serialized.bin"
MOCK_RUNNER = Path(__file__).with_name("mock_qnn_runner.py")


class PersistentQnnEstimatorTest(unittest.TestCase):
    def create_estimator(self, profile: bool = False):
        command = [sys.executable, str(MOCK_RUNNER)]
        if profile:
            command.append("--verbose")
        return PersistentQnnDepthEstimator(
            str(CONTEXT),
            runner_command=command,
            startup_timeout_s=5.0,
            inference_timeout_s=5.0,
            profile=profile,
        )

    def test_reuses_one_process_and_preserves_protocol(self):
        estimator = self.create_estimator(profile=True)
        try:
            pid = estimator._process.pid
            image = np.arange(np.prod(INPUT_SHAPE), dtype=np.float32).reshape(INPUT_SHAPE)
            expected = image[..., 0].reshape(1, 1, 518, 518)
            for _ in range(50):
                actual = estimator.predict(image)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(estimator._process.pid, pid)
            self.assertIsNotNone(estimator.last_timing["qnn_execute_ms"])
        finally:
            estimator.close()
        self.assertIsNotNone(estimator._process.returncode)

    def test_rejects_wrong_shape_and_dtype(self):
        estimator = self.create_estimator()
        try:
            with self.assertRaises(ValueError):
                estimator.predict(np.zeros((1, 3, 518, 518), dtype=np.float32))
            with self.assertRaises(TypeError):
                estimator.predict(np.zeros(INPUT_SHAPE, dtype=np.float64))
        finally:
            estimator.close()

    def test_reports_runner_exit_without_hanging(self):
        command = [sys.executable, "-c", "import sys; print('fatal', file=sys.stderr); sys.exit(7)"]
        with self.assertRaises(Exception):
            PersistentQnnDepthEstimator(
                str(CONTEXT), runner_command=command, startup_timeout_s=1.0
            )


if __name__ == "__main__":
    unittest.main()
