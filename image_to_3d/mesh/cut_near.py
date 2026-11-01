"""Take out of a mesh every face near another mesh (runtime/envs/main/bin/python).

usage: cut_near.py <in.ply> <near.ply> <out.ply> [distance, default 0.002]

Railings are found on the decimated surface (rails.py): on a dense voxel-scale surface a slab and a tube look alike.
The railing faces found there (rails.py's <out>_removed.ply) mark where the dense version's railings are: its faces
within `distance` of them go, the holes left closed on the GPU (perimeter ≤ 0.02).
"""
import sys
import time

import numpy as np
import torch
import trimesh
import cumesh
from image_to_3d.mesh.bvh import BVH

src, near, out = sys.argv[1:4]
dist = float(sys.argv[4]) if len(sys.argv) > 4 else 0.002
t0 = time.time()
m = trimesh.load(src, process=False)
r = trimesh.load(near, process=False)
bvh = BVH(torch.tensor(r.vertices, dtype=torch.float32, device='cuda'), torch.tensor(r.faces, dtype=torch.int32, device='cuda'))
c = torch.tensor(m.triangles_center, dtype=torch.float32, device='cuda')
d = torch.cat([bvh.unsigned_distance(c[i:i + 2000000], return_uvw=True)[0] for i in range(0, len(c), 2000000)]).cpu().numpy()
cut = d < dist
cm = cumesh.CuMesh()
cm.init(torch.tensor(m.vertices, dtype=torch.float32, device='cuda'), torch.tensor(np.asarray(m.faces)[~cut], dtype=torch.int32, device='cuda'))
cm.fill_holes(max_hole_perimeter=0.02)
kv, kf = cm.read()
k = trimesh.Trimesh(kv.cpu().numpy(), kf.cpu().numpy(), process=False)
k.remove_unreferenced_vertices()
k.export(out)
print(f'[cut_near] {cut.sum():,} of {len(m.faces):,} faces within {dist} taken out → {len(k.faces):,} ({time.time() - t0:.0f} s) → {out}', flush=True)
