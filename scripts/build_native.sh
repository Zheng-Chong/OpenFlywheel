#!/usr/bin/env bash
# Build OpenFlywheel native C++17 accelerations (macOS arm64/x86_64 & Linux x86_64/arm64):
#   1. src/ofw_native/_ofw_kin_geom<EXT_SUFFIX>  (Python/NumPy C-API zero-GIL kinematics + DLS-IK + BVH-SDF)
#   2. src/ofw_native/bin/ofw-hash               (Zero-dependency multi-threaded SHA-256 / JPEG / mirror pull CLI)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NATIVE_DIR="$ROOT/src/ofw_native"
OUT_DIR="${OFW_NATIVE_OUT_DIR:-$NATIVE_DIR}"
BIN_DIR="$OUT_DIR/bin"
PYTHON="${OFW_PYTHON:-python3}"
CXX="${CXX:-}"

if [ -z "$CXX" ]; then
  if command -v clang++ >/dev/null 2>&1; then
    CXX=clang++
  elif command -v g++ >/dev/null 2>&1; then
    CXX=g++
  else
    echo "[build_native] error: neither clang++ nor g++ found" >&2
    exit 1
  fi
fi

mkdir -p "$BIN_DIR"

echo "[build_native] CXX=$CXX PYTHON=$PYTHON OUT_DIR=$OUT_DIR"

SYSROOT_FLAGS=()
if [ "$(uname -s)" = "Darwin" ] && command -v xcrun >/dev/null 2>&1; then
  SDK_PATH="$(xcrun --show-sdk-path 2>/dev/null || true)"
  if [ -n "$SDK_PATH" ]; then
    SYSROOT_FLAGS+=(-isysroot "$SDK_PATH")
    if [ -d "$SDK_PATH/usr/include/c++/v1" ]; then
      SYSROOT_FLAGS+=(-isystem "$SDK_PATH/usr/include/c++/v1")
    fi
  fi
fi

# 1. Build standalone ofw-hash CLI
CLI_FLAGS=(-O3 -std=c++17 -Wall -Wextra -pthread ${SYSROOT_FLAGS[@]+"${SYSROOT_FLAGS[@]}"})
"$CXX" "${CLI_FLAGS[@]}" "$NATIVE_DIR/ofw_hash.cpp" -o "$BIN_DIR/ofw-hash"
echo "[build_native] built $BIN_DIR/ofw-hash"

if [ "${OFW_BUILD_CLI_ONLY:-0}" = "1" ]; then
  echo "[build_native] OFW_BUILD_CLI_ONLY=1; skipping _ofw_kin_geom"
  exit 0
fi

# 2. Build Python/NumPy C-API extension _ofw_kin_geom
# Optional overrides (OFW_PY_INC, OFW_NP_INC, OFW_EXT_SUFFIX) allow cross-building against
# container Python/NumPy headers on hosts without system numpy.
PY_INC="${OFW_PY_INC:-$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))')}"
NP_INC="${OFW_NP_INC:-$("$PYTHON" -c 'import numpy; print(numpy.get_include())')}"
EXT_SUFFIX="${OFW_EXT_SUFFIX:-$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX") or ".so")')}"
OUT_SO="$OUT_DIR/_ofw_kin_geom${EXT_SUFFIX}"

EXT_FLAGS=(-O3 -std=c++17 -fPIC -Wall -Wextra -pthread ${SYSROOT_FLAGS[@]+"${SYSROOT_FLAGS[@]}"} -I"$PY_INC" -I"$NP_INC")
if [ "$(uname -s)" = "Darwin" ]; then
  PY_ARCH="$("$PYTHON" -c 'import platform; print(platform.machine())')"
  if [ "$PY_ARCH" = "x86_64" ] || [ "$PY_ARCH" = "arm64" ]; then
    EXT_FLAGS+=(-arch "$PY_ARCH")
  fi
  EXT_FLAGS+=(-bundle -undefined dynamic_lookup)
else
  EXT_FLAGS+=(-shared)
fi

"$CXX" "${EXT_FLAGS[@]}" "$NATIVE_DIR/_ofw_kin_geom.cpp" -o "$OUT_SO"
echo "[build_native] built $OUT_SO"
