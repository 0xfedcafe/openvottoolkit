#!/bin/bash
# Sets up a cross-validation in <root> (README.md, "Setting up"):
#   setup.sh <root> [--python python3.12] [--cpu-only] [--cuda-arch "8.6;8.9"] [--jobs 8]
#
#   toolkits/upstream   the official toolkit 0.9.0 (commit 21a34c6)
#   venvs/fork          this checkout, installed in editable mode
#   venvs/upstream      the official toolkit 0.9.0
#   venvs/pypi071       vot-toolkit 0.7.1 from PyPI, with the old versions it needs
#   venvs/trackers      this checkout and what the trackers need (GPU trackers: PyTorch)
#   trackers/           ASMS; DAM4SAM and RMem with their weights (not with --cpu-only)
#   trackers.ini        the tracker registry, from trackers/trackers.ini.in
#
# PyTorch is installed from the default package index. For another CUDA build, set
# TORCH_INDEX_URL (for example https://download.pytorch.org/whl/cu126). Steps that are
# done are skipped when the script runs again.
set -euo pipefail
ROOT=${1:?usage: setup.sh <root> [options]}
shift
PYTHON=python3
CPU_ONLY=0
CUDA_ARCH="8.0;8.6;8.9;9.0"
JOBS=8
while [ $# -gt 0 ]; do
  case "$1" in
    --python) PYTHON=$2; shift 2 ;;
    --cpu-only) CPU_ONLY=1; shift ;;
    --cuda-arch) CUDA_ARCH=$2; shift 2 ;;
    --jobs) JOBS=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
CHECKOUT=$(dirname "$HERE")

UPSTREAM_COMMIT=21a34c67cc9f7a3ae4bf7fa7cd6e7477a9ef1f50
DAM4SAM_COMMIT=aad389b85c224bd408da8923e8fcb96410cf7e30
RMEM_COMMIT=9395801aa6db5c6c05288ec49466d1f735bc4a34
SAM2_WEIGHTS=https://dl.fbaipublicfiles.com/segment_anything_2/092824
RMEM_WEIGHTS="https://drive.usercontent.google.com/download?id=1jMqSOuF5t_W6U7UrKdaX6SH42GSnc78-&export=download&confirm=t"

step() { echo "$(date '+%F %T') == $*"; }

venv() {   # venv <name>: creates <root>/venvs/<name> unless it exists
  [ -x "$ROOT/venvs/$1/bin/python" ] && return 1
  "$PYTHON" -m venv "$ROOT/venvs/$1"
  "$ROOT/venvs/$1/bin/pip" install -q --upgrade pip
}

fetch() {   # fetch <folder> <url> <commit>: also checks out a clone that a stopped run left
  [ -d "$1" ] || git clone -q "$2" "$1"
  git -C "$1" checkout -q "$3"
}

download() {   # download <file> <url>: the file appears only when it is complete
  [ -f "$1" ] && return 0
  curl -sS -L --fail -o "$1.part" "$2"
  mv "$1.part" "$1"
}

step "the toolkits"
mkdir -p "$ROOT/toolkits" "$ROOT/trackers"
fetch "$ROOT/toolkits/upstream" https://github.com/votchallenge/toolkit.git "$UPSTREAM_COMMIT"
if venv fork; then "$ROOT/venvs/fork/bin/pip" install -q -e "$CHECKOUT"; fi
if venv upstream; then "$ROOT/venvs/upstream/bin/pip" install -q -e "$ROOT/toolkits/upstream"; fi
if venv pypi071; then
  # 0.7.1 does not run with the current attributee, class-registry and matplotlib.
  "$ROOT/venvs/pypi071/bin/pip" install -q vot-toolkit==0.7.1 attributee==0.1.9 "phx-class-registry<5" "matplotlib<3.9"
fi
for name in fork upstream pypi071; do
  "$ROOT/venvs/$name/bin/python" -c "import vot, trax; print('$name:', vot.__file__)"
  "$ROOT/venvs/$name/bin/pip" freeze > "$ROOT/venvs/$name.freeze.txt"
done

step "the tracker environment"
if venv trackers; then
  "$ROOT/venvs/trackers/bin/pip" install -q -e "$CHECKOUT"
  if [ "$CPU_ONLY" = 0 ]; then
    "$ROOT/venvs/trackers/bin/pip" install -q ${TORCH_INDEX_URL:+--index-url "$TORCH_INDEX_URL"} torch torchvision
    "$ROOT/venvs/trackers/bin/pip" install -q hydra-core==1.3.2 omegaconf==2.3.0 iopath==0.1.10 timm tqdm
  fi
fi
"$ROOT/venvs/trackers/bin/pip" freeze > "$ROOT/venvs/trackers.freeze.txt"

step "ASMS"
[ -x "$ROOT/trackers/asms/asms_vot" ] || bash "$HERE/trackers/asms/build.sh" "$ROOT" "$JOBS"

if [ "$CPU_ONLY" = 0 ]; then
  step "DAM4SAM and the SAM 2 extension (CUDA architectures $CUDA_ARCH)"
  fetch "$ROOT/trackers/DAM4SAM" https://github.com/jovanavidenovic/DAM4SAM.git "$DAM4SAM_COMMIT"
  # DAM4SAM looks for the large network in checkpoints/ and for the tiny one in its own
  # folder (determine_tracker in utils/utils.py).
  mkdir -p "$ROOT/trackers/DAM4SAM/checkpoints"
  for target in checkpoints/sam2.1_hiera_large.pt sam2.1_hiera_tiny.pt; do
    download "$ROOT/trackers/DAM4SAM/$target" "$SAM2_WEIGHTS/$(basename "$target")"
  done
  if ! ls "$ROOT"/trackers/DAM4SAM/sam2/_C*.so > /dev/null 2>&1; then
    (cd "$ROOT/trackers/DAM4SAM" && TORCH_CUDA_ARCH_LIST="$CUDA_ARCH" SAM2_BUILD_ALLOW_ERRORS=0 \
      "$ROOT/venvs/trackers/bin/python" setup.py build_ext --inplace > "$ROOT/trackers/build-sam2.log" 2>&1)
  fi

  step "RMem"
  fetch "$ROOT/trackers/RMem" https://github.com/Restricted-Memory/RMem.git "$RMEM_COMMIT"
  weights="$ROOT/trackers/RMem/aot_plus/pretrain_models/aotplus_R50_DeAOTL_Temp_pe_Slot_4_ema_20000.pth"
  # Google Drive answers a large file with a warning page unless the download is confirmed.
  download "$weights" "$RMEM_WEIGHTS"
  if [ "$(head -c 15 "$weights")" = "<!DOCTYPE html>" ]; then echo "RMem weights: got a web page"; exit 1; fi
  mkdir -p "$ROOT/trackers/rmem_out"
fi

step "the tracker registry"
sed -e "s|@PYTHON@|$ROOT/venvs/trackers/bin/python|g" -e "s|@WRAPPERS@|$HERE/trackers|g" \
    -e "s|@TRACKERS@|$ROOT/trackers|g" "$HERE/trackers/trackers.ini.in" > "$ROOT/trackers.ini"

step "done; next: $ROOT/venvs/fork/bin/python $HERE/crossval.py --root $ROOT plan"
