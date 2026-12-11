#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <opencv-4.12.0-source-dir> [scratch-build-dir]" >&2
  exit 1
fi

OPENCV_SRC="$1"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORK_DIR="${2:-/tmp/glimpse-opencv-android}"

UNITY_ANDROID="/Applications/Unity/Hub/Editor/6000.3.24f1/PlaybackEngines/AndroidPlayer"
CMAKE_BIN="$UNITY_ANDROID/SDK/cmake/3.22.1/bin/cmake"
NINJA_BIN="$UNITY_ANDROID/SDK/cmake/3.22.1/bin/ninja"
TOOLCHAIN="$UNITY_ANDROID/NDK/build/cmake/android.toolchain.cmake"
LLVM_STRIP="$UNITY_ANDROID/NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-strip"

EXPECTED_REV="49486f61fb25722cbcf586b7f4320921d46fb38e"
ACTUAL_REV="$(git -C "$OPENCV_SRC" rev-parse HEAD)"
if [ "$ACTUAL_REV" != "$EXPECTED_REV" ]; then
  echo "Unexpected OpenCV revision: $ACTUAL_REV (expected $EXPECTED_REV)" >&2
  exit 1
fi

COMMON_ARGS=(
  -G Ninja
  "-DCMAKE_MAKE_PROGRAM=$NINJA_BIN"
  "-DCMAKE_TOOLCHAIN_FILE=$TOOLCHAIN"
  -DANDROID_ABI=arm64-v8a
  -DANDROID_PLATFORM=android-29
  -DANDROID_STL=c++_static
  -DCMAKE_BUILD_TYPE=Release
  -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON
)

"$CMAKE_BIN" -S "$OPENCV_SRC" -B "$WORK_DIR/opencv" "${COMMON_ARGS[@]}" \
  "-DCMAKE_INSTALL_PREFIX=$WORK_DIR/install" \
  -DBUILD_LIST=core,imgproc,features2d,calib3d \
  -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_TESTS=OFF \
  -DBUILD_PERF_TESTS=OFF \
  -DBUILD_EXAMPLES=OFF \
  -DBUILD_ANDROID_EXAMPLES=OFF \
  -DBUILD_JAVA=OFF \
  -DBUILD_ANDROID_PROJECTS=OFF \
  -DBUILD_ANDROID_SERVICE=OFF \
  -DBUILD_opencv_gapi=OFF \
  -DWITH_IPP=OFF \
  -DWITH_ITT=OFF \
  -DWITH_OPENCL=OFF \
  -DWITH_OPENGL=OFF \
  -DWITH_QUIRC=OFF \
  -DWITH_PROTOBUF=OFF \
  -DWITH_KLEIDICV=OFF \
  -DWITH_JPEG=OFF \
  -DWITH_PNG=OFF \
  -DWITH_TIFF=OFF \
  -DWITH_WEBP=OFF \
  -DWITH_OPENEXR=OFF \
  -DWITH_OPENJPEG=OFF

"$CMAKE_BIN" --build "$WORK_DIR/opencv" --parallel 8

"$CMAKE_BIN" -S "$SCRIPT_DIR" -B "$WORK_DIR/wrapper" "${COMMON_ARGS[@]}" \
  "-DOpenCV_DIR=$WORK_DIR/opencv"

"$CMAKE_BIN" --build "$WORK_DIR/wrapper" --parallel 4

TARGET_DIR="$PROJECT_ROOT/Assets/Plugins/Android/arm64-v8a"
mkdir -p "$TARGET_DIR"
"$LLVM_STRIP" --strip-unneeded -o "$TARGET_DIR/libPhotoOpenCV.so" "$WORK_DIR/wrapper/libPhotoOpenCV.so"
echo "Built and stripped $TARGET_DIR/libPhotoOpenCV.so"
