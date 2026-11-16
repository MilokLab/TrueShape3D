"""Where the QEM step's smoothing may move the surface, read from the drawings (11-13 user: a grille or a pattern — a
normal shape — kept, a bonnet or a windscreen — a wide face — smoothed, the glass–body line kept). POST_DETAIL
(post_mesh.py; on by default since 11-13, the user's verdict on the pickup; 0 = the whole surface as before). No learned
component.

Off by default, on only where every drawing that sees the place shows it plain over a wide reach (11-13: the first
version — smoothing on by default, weakened where the picture's gradient was high — still took a third of the pickup's
grille folds: a grille's dark fill reads as plain between its slats; with the smoothing off, the user's verdict, the
grille stays).

Each drawn view (the views dir's real ones, their fitted cameras) renders the even mesh for its depth; a vertex is seen
where it is not behind that surface. The picture's lines are its luminance gradient over DETAIL_EDGE_Q (0.8) of the
object's own gradients (and at least DETAIL_EDGE_MIN, 0.1), the outline band left out (an outline is the silhouette,
not a line on the surface). The strength at a pixel rises from 0 at the smoothing's own reach (POST_SIGMA voxels in that
view's pixels) from the nearest line to 1 at DETAIL_WIDE (4) times that reach. A vertex takes the smallest strength of
the views that see it — a line nearby in any one keeps it —, DETAIL_UNSEEN (0) where none does, then its ring's
smallest. DETAIL_DUMP=<.npy>: the strengths saved (development).

    strength(V, F, views_dir, voxel, sigma) → torch [n] in [0, 1], record
"""
import json
import os

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

EDGE_Q = float(os.environ.get('DETAIL_EDGE_Q', '0.8'))
EDGE_MIN = float(os.environ.get('DETAIL_EDGE_MIN', '0.1'))
WIDE = float(os.environ.get('DETAIL_WIDE', '4'))
UNSEEN = float(os.environ.get('DETAIL_UNSEEN', '0'))
S = int(os.environ.get('DETAIL_PX', '1024'))
BAND = int(os.environ.get('DETAIL_BAND', '3'))      # px of the outline left out (at S)


def view_strength(path, reach_px):
    """The picture's smoothing strength at S²: 0 within reach_px of a drawn line, 1 from WIDE × reach_px on."""
    im = np.asarray(Image.open(path).convert('RGBA').resize((S, S), Image.BILINEAR), np.float32) / 255
    a = im[..., 3] > 0.5
    lum = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
    lum = ndimage.gaussian_filter(lum, 0.7)
    g = np.hypot(ndimage.sobel(lum, 0), ndimage.sobel(lum, 1))
    inner = ndimage.binary_erosion(a, iterations=BAND)
    thr = max(float(np.quantile(g[inner], EDGE_Q)) if inner.any() else 1.0, EDGE_MIN)
    lines = inner & (g > thr)
    dist = ndimage.distance_transform_edt(~lines)
    s = np.clip((dist - reach_px) / max((WIDE - 1) * reach_px, 1e-6), 0, 1)
    return s, a, dict(threshold=round(thr, 4), line_share=round(float(lines.sum() / max(inner.sum(), 1)), 3))


def strength(V, F, views_dir, voxel, sigma):
    from image_to_3d.repair import zoom_check as ZC
    Vn = V.detach().cpu().numpy() if torch.is_tensor(V) else np.asarray(V)
    Fn = F.detach().cpu().numpy() if torch.is_tensor(F) else np.asarray(F)
    meta = json.load(open(os.path.join(views_dir, 'transforms.json')))
    frames = {f['file_path']: f for f in meta['frames']}
    fov = float(meta['camera_angle_x'])
    f_ = 1.0 / np.tan(fov / 2)
    real = json.load(open(os.path.join(views_dir, 'views.json')))['real']
    W = np.stack([Vn[:, 0], -Vn[:, 2], Vn[:, 1]], 1).astype(np.float64)      # the cameras' world frame
    nv = len(Vn)
    best = np.full(nv, np.inf)                      # (inf: no view sees it)
    per = {}
    for name in real:
        c2w = np.array(frames[name]['transform_matrix'])
        _, dep, _ = ZC.render(Vn, Fn, c2w, fov, S)
        d0 = float(np.linalg.norm(c2w[:3, 3]))
        px = S / (2 * d0 * np.tan(fov / 2))                                # pixels per unit at the origin
        sm, obj, info = view_strength(os.path.join(views_dir, name), max(1.0, sigma * voxel * px))
        w2c = np.linalg.inv(c2w)
        c = W @ w2c[:3, :3].T + w2c[:3, 3]
        z = -c[:, 2]
        u = np.floor((f_ * c[:, 0] / z + 1) / 2 * S).astype(int)
        v = np.floor((1 - f_ * c[:, 1] / z) / 2 * S).astype(int)
        ok = (z > 0) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
        uu, vv = np.clip(u, 0, S - 1), np.clip(v, 0, S - 1)
        # seen: not behind the rendered surface (a pixel's and a voxel's slack), on the drawing's object
        ok &= np.isfinite(dep[vv, uu]) & (z <= dep[vv, uu] + 2 * voxel + 2 / px) & obj[vv, uu]
        best = np.where(ok, np.minimum(best, sm[vv, uu]), best)
        per[name] = dict(info, seen_vertices=int(ok.sum()))
    seen = np.isfinite(best)
    s0 = np.where(seen, best, UNSEEN)
    sf = s0[Fn].min(1)                              # a vertex takes its ring's smallest (one kept neighbour keeps it)
    sv = np.ones(nv)
    for k in range(3):
        np.minimum.at(sv, Fn[:, k], sf)
    rec = dict(vertices=int(nv), seen_vertices=int(seen.sum()), per_view=per, edge_q=EDGE_Q, wide=WIDE, unseen=UNSEEN,
               smoothed_share={'full': round(float((sv >= 0.99).mean()), 3), 'some': round(float(((sv > 0.01) & (sv < 0.99)).mean()), 3),
                               'none': round(float((sv <= 0.01).mean()), 3)})
    if os.environ.get('DETAIL_DUMP'):
        np.save(os.environ['DETAIL_DUMP'], sv.astype(np.float32))
    return torch.tensor(sv, dtype=torch.float32, device='cuda'), rec
