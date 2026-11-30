#!/bin/bash
# Builds the ASMS tracker into <root>/trackers/asms/asms_vot:
#   build.sh <root> [jobs]
#
# ASMS needs the TraX library and the OpenCV C++ libraries. Both are built from source
# into <root>/trackers/asms/prefix, OpenCV with only the three modules ASMS uses and as
# static libraries, so the binary depends on no library search path and needs no root
# access. The tracker sources are those of github.com/vojirt/asms, whose colotracker.h
# still includes the OpenCV 2 headers; the build points it at the current ones. Every
# source is fetched at a fixed version. Running the script again skips finished steps.
set -euo pipefail
ROOT=$(cd "$1" && pwd)
JOBS=${2:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
T="$ROOT/trackers/asms"
SRC="$T/src"
PREFIX="$T/prefix"

TRAX_COMMIT=a7f2a2c387834035f5060eb8f6cc6f6dd6d49fed
OPENCV_TAG=4.13.0
ASMS_COMMIT=779a828a8b3fea453518d419d1e71a82dbb38efb
INTEGRATION_COMMIT=f4a0b47d013a7b5aeae6ec491df174656ff2c83c

# The environment may point CC and CXX at a compiler without a C++ standard library.
export CC=${CC_FOR_ASMS:-gcc} CXX=${CXX_FOR_ASMS:-g++}

fetch() {   # fetch <folder> <url> <commit>
  if [ ! -d "$1" ]; then
    git clone -q "$2" "$1"
    git -C "$1" checkout -q "$3"
  fi
}

mkdir -p "$SRC"
fetch "$SRC/trax" https://github.com/votchallenge/trax.git "$TRAX_COMMIT"
fetch "$SRC/asms" https://github.com/vojirt/asms.git "$ASMS_COMMIT"
fetch "$SRC/integration" https://github.com/votchallenge/integration.git "$INTEGRATION_COMMIT"
[ -d "$SRC/opencv" ] || git clone -q --depth 1 --branch "$OPENCV_TAG" https://github.com/opencv/opencv.git "$SRC/opencv"
sed -i.orig -e 's|#include "cv.h"|#include <opencv2/opencv.hpp>|' -e '/#include "highgui.h"/d' "$SRC/asms/src/colotracker.h"

echo "== TraX"
# The TraX build file asks for a CMake older than current releases accept without the flag.
cmake -S "$SRC/trax" -B "$T/build/trax" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_POSITION_INDEPENDENT_CODE=ON > "$T/build-trax.log"
cmake --build "$T/build/trax" -j "$JOBS" >> "$T/build-trax.log"
cmake --install "$T/build/trax" >> "$T/build-trax.log"

echo "== OpenCV $OPENCV_TAG (core, imgproc, imgcodecs)"
cmake -S "$SRC/opencv" -B "$T/build/opencv" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib \
  -DBUILD_LIST=core,imgproc,imgcodecs -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
  -DBUILD_JAVA=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF \
  -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON \
  -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_ADE=OFF -DWITH_OPENCL=OFF -DWITH_LAPACK=OFF -DWITH_EIGEN=OFF \
  -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_OPENEXR=OFF \
  -DWITH_AVIF=OFF -DWITH_JPEGXL=OFF -DWITH_PROTOBUF=OFF -DWITH_FFMPEG=OFF \
  -DWITH_GSTREAMER=OFF -DWITH_GTK=OFF -DWITH_QT=OFF -DWITH_V4L=OFF -DWITH_1394=OFF > "$T/build-opencv.log"
cmake --build "$T/build/opencv" -j "$JOBS" >> "$T/build-opencv.log"
cmake --install "$T/build/opencv" >> "$T/build-opencv.log"

echo "== ASMS"
# TraX installs only its shared library on Linux, so the static one comes from its build tree.
cmake -S "$HERE" -B "$T/build/asms" -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR="$PREFIX/lib/cmake/opencv4" -DASMS_SOURCE="$SRC/asms" \
  -DVOT_HEADER_DIR="$SRC/integration/native" -DTRAX_HEADER="$PREFIX/include/trax.h" \
  -DTRAX_LIBRARY="$T/build/trax/libtraxstatic.a" > "$T/build-asms.log"
cmake --build "$T/build/asms" -j "$JOBS" >> "$T/build-asms.log" 2>&1
cp "$T/build/asms/asms_vot" "$T/asms_vot"
echo "built $T/asms_vot"
