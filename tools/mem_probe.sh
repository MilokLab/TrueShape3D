#!/bin/bash
# GPU memory probe of the generator's 1024 stages (10-15 optimisation, measurements only):
#   for each path (cascade = quality low, direct = quality high): the shape sampled, saved before decoding, decoded the
#   official way and in pieces (DEC_COMPARE=1: coordinates, vertices, peaks); then the texture on it (MEM_TRACE=1:
#   PyTorch's memory at named points of the texture conditioning, sampling and decoding)
# usage: tools/mem_probe.sh <run dir with views_fit/ and s0/> <out dir> [seed]
set -u
RUN=$(realpath "$1"); OUT=$(realpath -m "$2"); SEED=${3:-733864772}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
H=${I3D_HOME:-$ROOT/runtime}
PY=$H/envs/main/bin/python
export PYTHONPATH=$ROOT LD_LIBRARY_PATH=$H/syslib/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
mkdir -p "$OUT"
N=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['real']))" "$RUN/views_fit/views.json")
FP=""; [ -f "$RUN/s0/s_fuse.npz" ] && FP="$RUN/s0/s_fuse.npz"
for PIPE in cascade direct; do
  echo "== $PIPE"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$OUT/$PIPE.vram" &
  SMI=$!
  env PIPE=$PIPE TEX=0 POST=0 NUM_VIEWS=$N FUSE=hull FUSE_PARTS=$FP SEED=$SEED SEED_PICK=1 DEC_COMPARE=1 MEM_TRACE=1 \
      SAVE_RAW="$OUT/$PIPE.pt" $PY -m image_to_3d.generation.generate_mv "$OUT/$PIPE" "$RUN/views_fit" > "$OUT/$PIPE.log" 2>&1
  echo "shape rc=$?"
  if [ -f "$OUT/$PIPE.pt" ]; then
    env PIPE=$PIPE POST=0 NUM_VIEWS=$N FUSE=hull FUSE_PARTS=$FP SEED=$SEED MEM_TRACE=1 TEX_FROM="$OUT/$PIPE.pt" \
        SAVE_RAW="$OUT/${PIPE}_tex.pt" $PY -m image_to_3d.generation.generate_mv "$OUT/${PIPE}_tex" "$RUN/views_fit" > "$OUT/${PIPE}_tex.log" 2>&1
    echo "texture rc=$?"
  fi
  kill $SMI
  echo "device peak $(sort -n "$OUT/$PIPE.vram" | tail -1) MiB"
  grep -h -E "dec_compare|FAILED|\[mem\]|\[stage\] (decode|sample_shape|get_proj)" "$OUT/$PIPE.log" "$OUT/${PIPE}_tex.log" 2>/dev/null | cut -c1-220
done
