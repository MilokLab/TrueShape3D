"""Copies of Pixal3D's model files with each tensor stored in the dtype the model holds it in (once, at set-up).

The flow models' files are fp32 (5.4–5.6 GB each) while the models keep their torso in bf16 (99 % of the weights):
pixal3d.models.from_pretrained → load_state_dict casts every tensor with copy_ (round to nearest even) at each load.
Doing that cast here, once, gives the same values in half the file — generate_mv.fast_load reads <weights>/ckpts_native
first (10-15 optimisation: the loads were the generator's slowest part). Tensors already in their dtype are copied as
they are; nothing else changes. Checked: every tensor equal to the official load's.

usage: PYTHONPATH=. runtime/envs/main/bin/python tools/native_weights.py [<weights dir, default runtime/weights/Pixal3D>]
"""
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from image_to_3d import paths  # noqa: E402

W = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else paths.P3D_WEIGHTS)
sys.path.insert(0, paths.PIXAL3D)
from pixal3d import models as P  # noqa: E402

src_dir, out_dir = os.path.join(W, 'ckpts'), os.path.join(W, 'ckpts_native')
os.makedirs(out_dir, exist_ok=True)
for cfg_path in sorted(p for p in os.listdir(src_dir) if p.endswith('.json')):
    name = cfg_path[:-5]
    src = os.path.join(src_dir, name + '.safetensors')
    out = os.path.join(out_dir, name + '.safetensors')
    if not os.path.exists(src) or os.path.exists(out):
        continue
    cfg = json.load(open(os.path.join(src_dir, cfg_path)))
    with torch.device('meta'):
        m = getattr(P, cfg['name'])(**cfg['args'])
    want = {k: v.dtype for k, v in m.state_dict().items()}
    tensors, cast = {}, 0
    with safe_open(src, framework='pt', device='cpu') as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if k in want and t.dtype != want[k]:
                t = torch.empty(t.shape, dtype=want[k]).copy_(t)       # copy_, as load_state_dict does
                cast += 1
            tensors[k] = t.contiguous()
    if not cast:                                        # already as the model holds it: the original is read
        print(f'{name}: nothing to cast, the original kept', flush=True)
        continue
    save_file(tensors, out, metadata=meta)
    print(f'{name}: {cast} of {len(tensors)} tensors cast, {os.path.getsize(src) / 1e9:.2f} → {os.path.getsize(out) / 1e9:.2f} GB',
          flush=True)
    del tensors
