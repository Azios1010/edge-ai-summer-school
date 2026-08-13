#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QAIRT_ROOT="${QAIRT_ROOT:-/opt/qairt-2.45}"
BUILD_DIR="${QNN_RUNNER_BUILD_DIR:-${PROJECT_ROOT}/build/qnn_depth_runner}"

if [[ ! -f "${QAIRT_ROOT}/include/QNN/QnnInterface.h" ]]; then
  echo "ERROR: QAIRT headers not found at ${QAIRT_ROOT}/include/QNN" >&2
  echo "Set QAIRT_ROOT to the installed QAIRT 2.45 root." >&2
  exit 1
fi

cmake -S "${PROJECT_ROOT}/native/qnn_depth_runner" \
      -B "${BUILD_DIR}" \
      -DQAIRT_ROOT="${QAIRT_ROOT}" \
      -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" --config Release --parallel

echo "Built persistent QNN runner: ${BUILD_DIR}/qnn_depth_runner" >&2
