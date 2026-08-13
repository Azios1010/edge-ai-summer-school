import sys
print("Python:", sys.version)

try:
    import onnxruntime as ort
    print("ORT version:", ort.__version__)
    print("ORT providers:", ort.get_available_providers())
except ImportError:
    print("ORT: NOT INSTALLED")

try:
    import qai_appbuilder
    print("QAI AppBuilder: INSTALLED")
except ImportError:
    print("QAI AppBuilder: NOT INSTALLED")

import os
import subprocess

# Check libQnnHtp.so
result = subprocess.run(
    ["find", "/opt", "/usr/lib", "-name", "libQnnHtp.so", "-type", "f"],
    capture_output=True, text=True, timeout=10
)
print("libQnnHtp.so locations:", result.stdout.strip() or "NOT FOUND")

# Check QAIRT SDK
for d in os.listdir("/opt"):
    if "qairt" in d.lower() or "qnn" in d.lower():
        print("SDK dir:", d)

# Check /tmp mount type
result = subprocess.run(["mount"], capture_output=True, text=True, timeout=5)
for line in result.stdout.splitlines():
    if "/tmp" in line or "tmpfs" in line:
        print("Mount:", line.strip())

# Check /dev/shm
print("/dev/shm exists:", os.path.exists("/dev/shm"))

# Check LD_LIBRARY_PATH
print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH", "NOT SET"))

# Check model files
model_dir = "/tmp/depth_anything/models/depth_anything_v2_small"
if os.path.exists(model_dir):
    for root, dirs, files in os.walk(model_dir):
        for f in files:
            fp = os.path.join(root, f)
            print(f"Model file: {fp} ({os.path.getsize(fp)} bytes)")
