"""Quick QEM on the GPU (cumesh) — a proxy for detection, not the final mesh (runtime/envs/main/bin/python).

usage: simplify.py <in.ply> <out.ply> <faces target> [plain]
  plain: the collapse alone, no duplicate-face removal or non-manifold repair (those open edges: make_asset QEM_PRE)
"""
import sys
import time

import torch
import trimesh
import cumesh

src, out, target = sys.argv[1], sys.argv[2], int(sys.argv[3])
plain = sys.argv[4:5] == ['plain']
t0 = time.time()
m = trimesh.load(src, process=False)
c = cumesh.CuMesh()
c.init(torch.tensor(m.vertices, dtype=torch.float32, device='cuda'), torch.tensor(m.faces, dtype=torch.int32, device='cuda'))
c.simplify(target)
if not plain:
    c.remove_duplicate_faces()
    c.repair_non_manifold_edges()
v, f = c.read()
trimesh.Trimesh(v.cpu().numpy(), f.cpu().numpy(), process=False).export(out)
print(f'[simplify] {len(m.faces):,} → {f.shape[0]:,} faces ({time.time() - t0:.0f} s) → {out}', flush=True)
