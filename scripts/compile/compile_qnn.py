import os
import subprocess
import sys
import argparse

def run_cmd(cmd, env=None):
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, env=env)
    if result.returncode != 0:
        print(f"Error executing: {cmd}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Compile ONNX model to QNN context binary")
    parser.add_argument("--onnx", type=str, required=True, help="Path to input ONNX model")
    parser.add_argument("--float_bitwidth", type=int, default=16, choices=[16, 32], help="Float bitwidth precision (16 for FP16, 32 for FP32)")
    args = parser.parse_args()

    onnx_path = os.path.abspath(args.onnx)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # QAIRT SDK paths on QCS8550
    qairt_bin = "/opt/qairt-2.45/bin/aarch64-oe-linux-gcc11.2"
    qairt_lib = "/opt/qairt-2.45/lib/aarch64-oe-linux-gcc11.2"
    htp_backend = "/usr/lib/libQnnHtp.so"

    env = os.environ.copy()
    env["PATH"] = f"{qairt_bin}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{qairt_lib}:{env.get('LD_LIBRARY_PATH', '')}"

    os.chdir(output_dir)

    print(f"Step 1: Convert ONNX to QNN CPP model (Precision FP{args.float_bitwidth})")
    cmd1 = f"qnn-onnx-converter -i {onnx_path} -o model_qnn.cpp --float_bitwidth {args.float_bitwidth}"
    run_cmd(cmd1, env)

    print("Step 2: Generate QNN model library")
    cmd2 = f"qnn-model-lib-generator -c model_qnn.cpp -b aarch64-oe-linux-gcc11.2 -o qnn_model"
    run_cmd(cmd2, env)

    print("Step 3: Generate context binary")
    model_so = "qnn_model/aarch64-oe-linux-gcc11.2/libmodel_qnn.so"
    cmd3 = f"qnn-context-binary-generator --model {model_so} --backend {htp_backend} --output_dir . --binary_file model.serialized.bin"
    run_cmd(cmd3, env)

    print(f"Success! Compiled model saved to {output_dir}/model.serialized.bin")

if __name__ == "__main__":
    main()
