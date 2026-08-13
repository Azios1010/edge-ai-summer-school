#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QAIRT_ROOT="${QAIRT_ROOT:-/opt/qairt-2.45}"
BUILD_DIR="${QNN_RUNNER_BUILD_DIR:-${PROJECT_ROOT}/build/qnn_depth_runner}"
QNN_INCLUDE_DIR="${QNN_INCLUDE_DIR:-}"

if [[ -z "${QNN_INCLUDE_DIR}" ]]; then
  for candidate in \
    "${QAIRT_ROOT}/include/QNN" \
    "${QAIRT_ROOT}/include" \
    "/opt/qcom/qirp-sdk/include"; do
    if [[ -f "${candidate}/QnnInterface.h" ]] && \
       [[ -f "${candidate}/HTP/QnnHtpDevice.h" ]] && \
       [[ -f "${candidate}/System/QnnSystemInterface.h" ]]; then
      QNN_INCLUDE_DIR="${candidate}"
      break
    fi
  done
fi

required_headers=(
  QnnCommon.h
  QnnDevice.h
  QnnInterface.h
  QnnTypes.h
  HTP/QnnHtpDevice.h
  HTP/QnnHtpPerfInfrastructure.h
  System/QnnSystemInterface.h
)

missing_headers=()
for header in "${required_headers[@]}"; do
  if [[ ! -f "${QNN_INCLUDE_DIR}/${header}" ]]; then
    missing_headers+=("${header}")
  fi
done

if (( ${#missing_headers[@]} > 0 )); then
  echo "ERROR: incomplete QNN headers under '${QNN_INCLUDE_DIR:-<not found>}'" >&2
  printf '  missing: %s\n' "${missing_headers[@]}" >&2
  echo "Set QNN_INCLUDE_DIR to the directory containing QnnInterface.h, HTP/, and System/." >&2
  exit 1
fi

echo "QAIRT runtime root: ${QAIRT_ROOT}" >&2
echo "QNN header root: ${QNN_INCLUDE_DIR}" >&2

cmake -S "${PROJECT_ROOT}/native/qnn_depth_runner" \
      -B "${BUILD_DIR}" \
      -DQAIRT_ROOT="${QAIRT_ROOT}" \
      -DQNN_INCLUDE_DIR="${QNN_INCLUDE_DIR}" \
      -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" --config Release --parallel

echo "Built persistent QNN runner: ${BUILD_DIR}/qnn_depth_runner" >&2
