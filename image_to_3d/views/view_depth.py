"""MoGe-2 depth of cut-out views for panels.py's side direction (run with runtime/envs/mono/bin/python).

usage: view_depth.py <in.npz: <key>_rgb (H×W×3 uint8), <key>_m (H×W bool) per view> <out.npz: <key> depth H×W>
       view_depth.py --cache <dir>   every <dir>/<k>_req.npz (panels.py DEPTH_DEFER) → <dir>/<k>.npy, in one load
Each view on white, a narrow field of view (15°: the turnaround's views are orthographic). The depth is relative —
panels.py only correlates its per-row nearest value with the side view's outline.
"""
import sys

import numpy as np
import torch


def depth(model, rgb, m):
    a = np.where(m[..., None], rgb, 255).astype(np.float32)
    x = torch.tensor(a, device='cuda').permute(2, 0, 1) / 255
    with torch.no_grad():
        o = model.infer(x, fov_x=15.0)
    return o['depth'].float().cpu().numpy()


def main():
    from moge.model.v2 import MoGeModel
    from image_to_3d import held
    model = held('moge2', lambda: MoGeModel.from_pretrained('Ruicheng/moge-2-vitl-normal')).to('cuda').eval()
    if sys.argv[1] == '--cache':
        import glob
        import os
        for f in sorted(glob.glob(os.path.join(sys.argv[2], '*_req.npz'))):
            z = np.load(f)
            np.save(f[:-8] + '.npy', depth(model, z['v_rgb'], z['v_m']))
            os.remove(f)
        return
    src, out = sys.argv[1:3]
    z = np.load(src)
    res = {k[:-4]: depth(model, z[k], z[k[:-4] + '_m']) for k in z.files if k.endswith('_rgb')}
    np.savez_compressed(out, **res)


if __name__ == '__main__':
    main()
