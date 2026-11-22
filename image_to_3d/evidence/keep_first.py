"""The regeneration kept to the places the integration changed (11-22 user: a biplane's tail — the first shape held its
fin's cloth; the regeneration, on the same 32³ skeleton but three cells under the lower wing, redrew the whole shape:
of the tail's 1,044 shape tokens 122 went and 60 came, and the cloth went with them). The second pass is a new sample
of the whole object — the structure it is given decides the big parts, the rest is drawn anew — so a part the first
shape had right is lost wherever the regeneration draws it otherwise.

Here the shape is taken from the regeneration only around the cells the integration added or removed (KEEP_NEAR cells,
32³) and from the first shape everywhere else; the two overlap by one cell at the seam (the first shape's faces end one
cell nearer the change than the regeneration's begin), so the closing (solidify) joins them as one solid. A face goes
by the cell of its centre. The regeneration's whole mesh stays beside it (raw_regen.pt). KEEP_FIRST=0: the
regeneration's whole shape, as before.

usage: python -m image_to_3d.evidence.keep_first <first raw.pt> <regen raw.pt> <integrate dir>
"""
import json
import os
import shutil
import sys

import numpy as np
import torch
from scipy import ndimage

KEEP_FIRST = os.environ.get('KEEP_FIRST', '1') == '1'
KEEP_NEAR = int(os.environ.get('KEEP_NEAR', '2'))      # cells (32³) around a changed cell taken from the regeneration
G = 32


def face_cells(V, F):
    c = V[F].mean(1)
    return np.clip(((c + 0.5) * G).astype(int), 0, G - 1)


def main():
    first, regen, idir = sys.argv[1:4]
    rec = dict(on=KEEP_FIRST, near=KEEP_NEAR)
    a = torch.load(first, weights_only=False, map_location='cpu')
    b = torch.load(regen, weights_only=False, map_location='cpu')
    o1 = np.zeros((G,) * 3, bool)
    o1[tuple(np.asarray(a['structure32']).astype(int).T)] = True
    o2 = np.zeros((G,) * 3, bool)
    o2[tuple(np.load(os.path.join(idir, 'structure.npz'))['coords32'].astype(int).T)] = True
    changed = o1 ^ o2
    rec['changed_cells'] = int(changed.sum())
    if not KEEP_FIRST or not changed.any():
        json.dump(rec, open(os.path.join(idir, 'keep_first.json'), 'w'), indent=1)
        return
    box = np.ones((3, 3, 3), bool)
    near_b = ndimage.binary_dilation(changed, structure=box, iterations=KEEP_NEAR)
    near_a = ndimage.binary_dilation(changed, structure=box, iterations=max(KEEP_NEAR - 1, 0)) if KEEP_NEAR > 1 else changed
    Va, Fa = a['vertices'].float().numpy(), a['faces'].long().numpy()
    Vb, Fb = b['vertices'].float().numpy(), b['faces'].long().numpy()
    ka = ~near_a[tuple(face_cells(Va, Fa).T)]
    kb = near_b[tuple(face_cells(Vb, Fb).T)]

    def compact(V, F):
        used = np.unique(F)
        remap = np.full(len(V), -1, np.int64)
        remap[used] = np.arange(len(used))
        return V[used], remap[F]
    VA, FA = compact(Va, Fa[ka])
    VB, FB = compact(Vb, Fb[kb])
    V = np.concatenate([VA, VB]).astype(np.float32)
    F = np.concatenate([FA, FB + len(VA)])
    shutil.copy2(regen, os.path.join(os.path.dirname(regen), 'raw_regen.pt'))
    out = dict(b)
    out['vertices'] = torch.from_numpy(V).to(b['vertices'].dtype)
    out['faces'] = torch.from_numpy(F).to(b['faces'].dtype)
    out['kept_first'] = dict(first_faces=int(ka.sum()), regen_faces=int(kb.sum()))
    torch.save(out, regen)
    rec.update(first_faces=int(ka.sum()), of_first=int(len(Fa)), regen_faces=int(kb.sum()), of_regen=int(len(Fb)),
               regen_cells=int(near_b.sum()))
    json.dump(rec, open(os.path.join(idir, 'keep_first.json'), 'w'), indent=1)
    print(f'[keep_first] {rec["changed_cells"]} changed cells: the regeneration within {KEEP_NEAR} cells of them '
          f'({rec["regen_faces"]:,} of {rec["of_regen"]:,} faces), the first shape elsewhere '
          f'({rec["first_faces"]:,} of {rec["of_first"]:,})', flush=True)


if __name__ == '__main__':
    main()
