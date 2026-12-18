#!/usr/bin/env bash
# One-time install of everything the 3D asset maker runs on, into runtime/ (or $I3D_HOME): three Python environments,
# the outside sources at the tested commits, the CUDA extensions built for this GPU, and the model weights.
#
#   setup/install.sh                 everything (about 34 GB when done: 18 GB under runtime/ — PyTorch and the packages the
#                                    three environments pin alike installed once, 10-29 — and 16 GB of model caches in
#                                    ~/.cache; 1–2 h depending on the network)
#   setup/install.sh --no-weights    environments only (setup/download_weights.py later)
#
# Needs: Linux x86_64 or WSL2, an NVIDIA GPU of the RTX 30 series or newer (8 GB), git, gcc/g++ 11–13 (CUDA 12.4's
# nvcc takes no newer host compiler — where the default is newer, gcc-13/g++-13 are used: sudo apt install g++-13),
# Python 3.12 with venv (python3.12 on PATH, or I3D_BASE_PY=<a Python 3.12>: uv python install 3.12, or conda), and a
# Hugging Face login with access to the gated models (README). Run again after a failure: finished steps are skipped.
set -euo pipefail

ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
H=${I3D_HOME:-$ROOT/runtime}
SRC=$H/src
REQ=$ROOT/setup
JOBS=${MAX_JOBS:-2}                  # parallel compile jobs (each takes 2–4 GB of RAM)
WEIGHTS=1
[ "${1:-}" = "--no-weights" ] && WEIGHTS=0

say() { printf '\n== %s\n' "$*"; }
die() { printf '\n!! %s\n' "$*" >&2; exit 1; }
done_() { [ -f "$H/.done_$1" ]; }
mark() { touch "$H/.done_$1"; }

mkdir -p "$H" "$SRC" "$H/tmp"
export TMPDIR=$H/tmp                 # (pip's builds and the CUDA installer unpack several GB here, not in /tmp)

# ---------------------------------------------------------------------------------------------------------------- checks
say "checks"
[ "$(uname -m)" = x86_64 ] || die "x86_64 Linux only"
command -v nvidia-smi >/dev/null || die "no NVIDIA driver (nvidia-smi) — under WSL2 install the Windows driver"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)
echo "GPU: $GPU (compute $CAP)"
awk -v c="$CAP" 'BEGIN { exit !(c >= 8.0) }' || die "compute capability $CAP: FlashAttention 2 needs 8.0+ (RTX 30 series or newer)"
command -v git >/dev/null || die "git missing (sudo apt install git)"
command -v g++ >/dev/null || die "g++ missing (sudo apt install build-essential)"
# (12-05) the host compiler for the CUDA 12.4 builds: g++ 11–13 as it is; newer (Ubuntu 26.04: 15) → gcc-13/g++-13
if [ "$(g++ -dumpversion | cut -d. -f1)" -gt 13 ]; then
  command -v g++-13 >/dev/null && command -v gcc-13 >/dev/null \
    || die "g++ $(g++ -dumpversion) is newer than CUDA 12.4 takes (11–13): sudo apt install gcc-13 g++-13"
  export CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13 NVCC_CCBIN=g++-13
fi
echo "compiler: $(${CXX:-g++} --version | head -1)"
# (12-05) 3.12: the newest Python every pinned wheel has — NATTEN 0.17.5 (NAF's neighbourhood attention, the one build
# for PyTorch 2.6) stops at 3.12, and a newer NATTEN takes another kernel path in NAF
BASE_PY=${I3D_BASE_PY:-$(command -v python3.12 || true)}
[ -n "$BASE_PY" ] || die "Python 3.12 missing (I3D_BASE_PY=<a Python 3.12>: uv python install 3.12, or a conda Python 3.12)"
"$BASE_PY" -c 'import sys, ensurepip; assert sys.version_info[:2] == (3, 12)' 2>/dev/null \
  || die "$BASE_PY is not a Python 3.12 with venv"
FREE=$(df -BG --output=avail "$H" | tail -1 | tr -dc 0-9)
echo "free space at $H: ${FREE} GB"
[ "$FREE" -ge 40 ] || echo "!! less than 40 GB free — about 37 GB stays (environments ~10.5, weights ~26), and the install peaks a few GB above (the CUDA toolkit for the build, one fp32 original at a time)"

# --------------------------------------------------------------------------------------------- outside sources (pinned)
clone() {  # url dir commit — that commit alone (11-02: the full histories took 1.1 GB, TRELLIS.2's 0.8)
  if [ ! -d "$SRC/$2/.git" ]; then
    git init -q "$SRC/$2" && git -C "$SRC/$2" remote add origin "$1"
  fi
  if git -C "$SRC/$2" fetch -q --depth 1 origin "$3" 2>/dev/null; then
    git -C "$SRC/$2" checkout -q FETCH_HEAD
  else                                      # (a server that will not hand over one commit: the history, as before)
    git -C "$SRC/$2" fetch -q origin && git -C "$SRC/$2" checkout -q "$3"
  fi
  git -C "$SRC/$2" submodule update -q --init --recursive --depth 1
}
if ! done_ sources; then
  say "sources"
  clone https://github.com/TencentARC/Pixal3D.git Pixal3D f7cf38429b0bd264f1995f0f8743a88b1c728b94
  clone https://github.com/microsoft/TRELLIS.2.git TRELLIS.2 75fbf0183001ed9876c8dbb35de6b68552ee08bd   # (o-voxel)
  clone https://github.com/JeffreyXiang/CuMesh.git CuMesh 12289e1062f0603f2f0d0771b02e1395d247f26f
  clone https://github.com/JeffreyXiang/FlexGEMM.git FlexGEMM 6dd94a859c26ee8246888502eada3dd8ad85532e
  mark sources
fi

# ------------------------------------------------------------------------------------ CUDA 12.4 toolkit (building only)
# The extensions compile against the CUDA the PyTorch wheels were built with (12.4). An existing 12.4 (CUDA_HOME or
# /usr/local/cuda-12.4) is used as it is; otherwise NVIDIA's toolkit is installed without root under runtime/cuda-12.4.
CUDA=${CUDA_HOME:-}
for c in "$CUDA" /usr/local/cuda-12.4 "$H/cuda-12.4"; do
  if [ -n "$c" ] && [ -x "$c/bin/nvcc" ] && "$c/bin/nvcc" --version | grep -q "release 12.4"; then CUDA=$c; break; fi
  CUDA=
done
if [ -z "$CUDA" ]; then
  say "CUDA 12.4.1 toolkit → $H/cuda-12.4 (download 4.3 GB)"
  RUN=$H/tmp/cuda_12.4.1_550.54.15_linux.run
  if [ ! -f "$RUN" ]; then
    wget --progress=dot:giga -O "$RUN.part" \
      https://developer.download.nvidia.com/compute/cuda/12.4.1/local_installers/cuda_12.4.1_550.54.15_linux.run
    mv "$RUN.part" "$RUN"
  fi
  # (--nox11: without it the installer, run from a script, tries to open an xterm and stops)
  if ! sh "$RUN" --nox11 --silent --toolkit --toolkitpath="$H/cuda-12.4" --no-man-page --override --tmpdir="$H/tmp"; then
    # (12-05) NVIDIA's installer program needs libxml2.so.2, which newer systems lack (Ubuntu 26.04: libxml2.so.16).
    # The toolkit's parts are then taken from the runfile as they are — each one bin/, nvvm/, targets/x86_64-linux/ and
    # the include, lib64 links into it, what the installer itself puts together — the tools with a GUI left out.
    say "the CUDA installer did not run: the toolkit's parts taken from the runfile"
    rm -rf "$H/cuda-12.4" "$H/tmp/cuda_x"
    sh "$RUN" --noexec --target "$H/tmp/cuda_x" >/dev/null
    mkdir -p "$H/cuda-12.4"
    for p in "$H/tmp/cuda_x/builds"/*/; do
      case $(basename "$p") in
        bin|integration|nsight_*|cuda_nsight|cuda_nvvp|cuda_gdb|cuda_documentation|cuda_demo_suite|nvidia_fs) continue ;;
      esac
      tar -C "$p" -cf - . | tar -C "$H/cuda-12.4" -xf -
    done
    rm -rf "$H/tmp/cuda_x"
    "$H/cuda-12.4/bin/nvcc" --version | grep -q "release 12.4" || die "the CUDA 12.4 toolkit could not be put together"
  fi
  rm -f "$RUN"
  CUDA=$H/cuda-12.4
fi
echo "CUDA toolkit: $CUDA"
# (12-05) glibc 2.41+ (Ubuntu 26.04: 2.43) declares sinpi, cospi, rsqrt and their float forms noexcept, and CUDA 12.4's
# own declarations of them do not say so — every .cu stops at that clash. The toolkit installed here (for the build only)
# gets the noexcept on those six, as later CUDA releases have it; a toolkit of the system's is left as it is.
GLIBC=$(getconf GNU_LIBC_VERSION | awk '{print $2}')
MF=$H/cuda-12.4/include/crt/math_functions.h
if [ "$CUDA" = "$H/cuda-12.4" ] && awk -v v="$GLIBC" 'BEGIN { split(v, a, "."); exit !(a[1] > 2 || (a[1] == 2 && a[2] >= 41)) }' \
   && ! grep -q I3D_GLIBC_NOEXCEPT "$MF"; then
  python3 - "$MF" <<'PY'
import re, sys
p = sys.argv[1]; t = open(p).read()
t, n = re.subn(r'^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (?:double|float)\s+(?:sinpi|sinpif|cospi|cospif|rsqrt|rsqrtf)\((?:double|float) x\));',
               r'\1 I3D_GLIBC_NOEXCEPT;', t, flags=re.M)
assert n == 6, f'math_functions.h: {n} of the 6 declarations found'
head = '#if defined(__cplusplus)\n#define I3D_GLIBC_NOEXCEPT noexcept (true)\n#else\n#define I3D_GLIBC_NOEXCEPT\n#endif\n'
i = t.index('extern __DEVICE_FUNCTIONS_DECL__')
t = t[:i] + head + t[i:]
open(p, 'w').write(t)
print('math_functions.h: noexcept on the 6 declarations (glibc 2.41+)')
PY
fi
export CUDA_HOME=$CUDA PATH=$CUDA/bin:$PATH TORCH_CUDA_ARCH_LIST=$CAP MAX_JOBS=$JOBS

# ------------------------------------------------------------------------------------------------------- environments
# (10-29 user) the packages the three lists pin alike — PyTorch 2.6.0+cu124 and its CUDA libraries among them, 4.2 GB an
# environment — installed once into envs/shared; each environment reads them through a .pth after its own
# site-packages (its own versions win). The CUDA extensions are built against that one PyTorch.
SHARED=$H/envs/shared
python3 - "$REQ" "$H/tmp/shared.txt" <<'PY'
import sys
req, out = sys.argv[1], sys.argv[2]
lists = [[l.strip() for l in open(f'{req}/requirements-{n}.txt') if l.strip() and not l.startswith('#')] for n in ('main', 'geo', 'mono')]
common = [l for l in lists[0] if not l.startswith('-') and 'git+' not in l and all(l in x for x in lists[1:])]
opts = [l for l in lists[0] if l.startswith('--')]
open(out, 'w').write('\n'.join(opts + common) + '\n')
print(f'shared: {len(common)} packages')
PY
if ! done_ env_shared; then
  say "envs/shared (the packages all three environments pin alike)"
  [ -x "$SHARED/bin/python" ] || "$BASE_PY" -m venv "$SHARED"
  "$SHARED/bin/pip" install -q "pip==26.2.1"
  "$SHARED/bin/pip" install -q --no-deps -r "$H/tmp/shared.txt"
  mark env_shared
fi
SHARED_SITE=$("$SHARED/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
venv() {  # name requirements-file setuptools-version
  local E=$H/envs/$1
  [ -x "$E/bin/python" ] || "$BASE_PY" -m venv "$E"
  echo "$SHARED_SITE" > "$("$E/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/_i3d_shared.pth"
  "$E/bin/pip" install -q "pip==26.2.1" "setuptools==$3" "wheel==0.48.0"
  # the wheels first (torch among them), then the packages built from source: FlexGEMM compiles against that torch
  # (--no-build-isolation), the pure-Python ones get their own build tools as pip does by default (Depth Anything 3:
  # hatchling, which the environment itself does not need)
  grep -v 'git+' "$REQ/$2" | grep -vxF -f <(grep -v '^--' "$H/tmp/shared.txt") > "$H/tmp/$1.wheels.txt"
  { grep '^--' "$REQ/$2"; grep 'git+' "$REQ/$2" | grep -v FlexGEMM || true; } > "$H/tmp/$1.src.txt"
  { grep '^--' "$REQ/$2"; grep 'git+' "$REQ/$2" | grep FlexGEMM || true; } > "$H/tmp/$1.cuda.txt"
  "$E/bin/pip" install -q --no-deps -r "$H/tmp/$1.wheels.txt"
  if grep -q 'git+' "$H/tmp/$1.src.txt"; then "$E/bin/pip" install -q --no-deps --src "$SRC" -r "$H/tmp/$1.src.txt"; fi
  if grep -q 'git+' "$H/tmp/$1.cuda.txt"; then
    "$E/bin/pip" install -q --no-deps --no-build-isolation --src "$SRC" -r "$H/tmp/$1.cuda.txt"
  fi
}
if ! done_ env_main; then
  say "envs/main (Pixal3D, SAM 3, DINOv3, BiRefNet)"
  venv main requirements-main.txt 84.0.0
  say "CUDA extensions for compute $CAP: CuMesh, FlexGEMM, o-voxel (20–60 min)"
  for d in CuMesh FlexGEMM TRELLIS.2/o-voxel; do
    "$H/envs/main/bin/pip" install -q --no-deps --no-build-isolation "$SRC/$d"
  done
  mark env_main
fi
if ! done_ env_geo; then
  say "envs/geo (VGGT-1B-Commercial, MapAnything)"
  venv geo requirements-geo.txt 79.0.1
  mark env_geo
fi
if ! done_ env_mono; then
  say "envs/mono (Depth Anything 3, MoGe-2)"
  venv mono requirements-mono.txt 79.0.1
  mark env_mono
fi

# ------------------------------------------------- the reduction (pmp-library's decimation, MIT, changed) → bin/pmp_reduce
# (12-19: in place of 11-28's adaptive remesher pmp_remesh — a new mark, so an installed runtime builds it on its next run)
if ! done_ pmp_reduce; then
  say "pmp_reduce (the master's and the LODs' reduction; pmp-library 3.0.0, built with cmake from pip)"
  clone https://github.com/pmp-library/pmp-library.git pmp-library 3.0.0
  "$H/envs/main/bin/pip" install -q cmake
  "$H/envs/main/bin/cmake" -S "$REQ/pmp_reduce" -B "$H/tmp/pmp_build" -DPMP_DIR="$SRC/pmp-library" >/dev/null
  "$H/envs/main/bin/cmake" --build "$H/tmp/pmp_build" -j "$JOBS" >/dev/null
  mkdir -p "$H/bin" && cp "$H/tmp/pmp_build/pmp_reduce" "$H/bin/" && rm -rf "$H/tmp/pmp_build"
  rm -f "$H/bin/pmp_remesh"
  mark pmp_reduce
fi

# -------------------------------------------------------------- OpenGL libraries, without root (when the system has none)
if ! ldconfig -p | grep -q 'libOpenGL.so.0' && [ ! -d "$H/syslib/root" ]; then
  say "OpenGL libraries → $H/syslib (the system has none)"
  mkdir -p "$H/syslib" && cd "$H/syslib"
  apt-get download libopengl0 libglx0 libglvnd0 >/dev/null
  for d in ./*.deb; do dpkg -x "$d" root; done
  cd "$ROOT"
fi

# ------------------------------------------------------------------------------------------------------------ check
say "imports"
cd "$ROOT"
PYTHONPATH=$ROOT LD_LIBRARY_PATH=$H/syslib/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-} "$H/envs/main/bin/python" -c "
from image_to_3d import make_asset, webui      # (first: it answers the imports of the packages left out)
import torch, flash_attn, natten, cumesh, flex_gemm, o_voxel, transformers
print('main ok — torch', torch.__version__, 'cuda', torch.cuda.is_available())"
PYTHONPATH=$ROOT "$H/envs/geo/bin/python" -c "from image_to_3d.camera import geo_cameras; import vggt, mapanything; print('geo ok')"
PYTHONPATH=$ROOT "$H/envs/mono/bin/python" -c "from image_to_3d.camera import geo_witness; import depth_anything_3.api, moge; print('mono ok')"

if [ "$CUDA" = "$H/cuda-12.4" ] && [ -z "${I3D_KEEP_CUDA:-}" ]; then
  echo "(the CUDA toolkit installed here is needed only to build: removed, 7 GB — I3D_KEEP_CUDA=1 keeps it)"
  rm -rf "$H/cuda-12.4"
fi
if [ "$WEIGHTS" = 1 ]; then
  say "weights"
  PYTHONPATH=$ROOT "$H/envs/main/bin/python" "$ROOT/setup/download_weights.py"
fi
rm -rf "$H/tmp"
say "done — start it with ./asset_maker.sh (Windows: double-click asset_maker.cmd)"
