"""Where each view was drawn from: the generated shape checked against the pictures, and the side view's camera fitted
to them (runtime/envs/main/bin/python).

usage: cameras.py check <mesh.ply | raw.pt> <views_dir> [out.json]
       cameras.py fit   <mesh.ply | raw.pt> <views_dir> <out_views_dir> [frame indices, default every real view but the main]
       cameras.py coherent <views_dir> <out_views_dir> [frame indices]   (default in make_asset.py: no shape needed)

The generator (Pixal3D) is told where its cameras stand: the front straight ahead, the side exactly 90° round, both at
eye level, 20° field of view. A turnaround sheet drawn by hand or by an image generator does not keep to that — a side
"view" seen a little from above or from the front quarter — and the generator then puts each picture's features where
the assumed rays go: parts doubled, a wing read as thick as the oblique view is tall (the da Vinci glider, the
paraglider). Nothing measured it.

check  the shape seen through each view's camera against that view's picture: IoU of the silhouettes, the share of
       the picture the shape leaves uncovered, and the share of the shape outside the picture (what it made up)
fit    the camera of one view (the side) fitted to a shape made WITHOUT that view (the front alone: its depth comes from
       the generator's learned prior, not from the camera being fitted): yaw / pitch / roll around the object, coarse
       to fine, each candidate's silhouette framed to the picture's box (height and centre: how prepare_views.py framed
       it) and scored by IoU. The views directory is copied with the fitted camera in transforms.json (Pixal3D takes a
       camera per frame) and the picture re-framed to the box the fitted camera sees.
       Feed-forward geometry models were tried for this first (geo_cameras.py, 2026-10-04): on these sheets VGGT
       read a true 90° side as 67–70° and MASt3R from 16° to 67° (both read the near-orthographic drawings as
       wide-angle photographs, 40–85° field of view), so their poses are not used as they come.
"""
import itertools
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import trimesh
from PIL import Image

from image_to_3d import raster as dr
from image_to_3d import paths
from image_to_3d.paths import label_font

D0 = 3.1192049980163574


def load_mesh(path):
    if path.endswith('.pt'):
        r = torch.load(path, weights_only=False)
        return r['vertices'].float().numpy(), r['faces'].numpy()
    m = trimesh.load(path, process=False)
    return np.asarray(m.vertices, np.float32), np.asarray(m.faces)


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def camera(c2w0, yaw=0.0, pitch=0.0, roll=0.0):
    """A rig camera (camera-to-world, world Z up) turned around the object: yaw about world Z, pitch about the
    camera's own right axis (positive: looking down from above), roll about its line of sight."""
    c2w = np.array(c2w0, np.float64)
    R, t = c2w[:3, :3], c2w[:3, 3]
    Rr = rot('z', roll)                              # in camera axes (OpenGL: x right, y up, z back)
    Rp = rot('x', -pitch)
    Ry = rot('z', yaw)                               # world Z
    Rn = Ry @ R @ Rp @ Rr
    # the camera turned with the world rotation that turns its view direction: the position follows its axis
    back = Rn[:, 2]                                  # camera +Z (it looks along −Z)
    out = np.eye(4)
    out[:3, :3] = Rn
    out[:3, 3] = back * np.linalg.norm(t)
    return out


class Renderer:
    def __init__(self, V, F, S=1024):
        self.ctx = dr.RasterizeCudaContext()
        P = torch.tensor(V, dtype=torch.float32, device='cuda')
        self.W = torch.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)      # generator frame → the cameras' world
        self.F = torch.tensor(F, dtype=torch.int32, device='cuda')
        self.S = S

    def silhouette(self, c2w, fov):
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device='cuda')
        c = self.W @ w2c[:3, :3].T + w2c[:3, 3]
        f = 1.0 / np.tan(fov / 2)                                     # NDC focal
        w = -c[:, 2]
        clip = torch.stack([f * c[:, 0], f * c[:, 1], 0.5 * w, w], 1)[None].contiguous()
        rast, _ = dr.rasterize(self.ctx, clip, self.F, (self.S, self.S))
        return (rast[0, ..., 3] > 0).flip(0)                          # row 0 at the top, as the picture


def boxof(m):
    ys, xs = torch.nonzero(m, as_tuple=True)
    if len(ys) == 0:
        return None
    return xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1


def iou(a, b):
    return ((a & b).sum() / (a | b).sum().clamp(min=1)).item()


def reframe(alpha, src_box, dst_box, S):
    """The picture's mask moved and scaled so its box lands on dst_box (height and centre)."""
    x0, y0, x1, y1 = src_box
    X0, Y0, X1, Y1 = dst_box
    s = (Y1 - Y0) / max(1, (y1 - y0))
    cx, cy, CX, CY = (x0 + x1) / 2, (y0 + y1) / 2, (X0 + X1) / 2, (Y0 + Y1) / 2
    ys, xs = torch.meshgrid(torch.arange(S, device='cuda'), torch.arange(S, device='cuda'), indexing='ij')
    sx = ((xs - CX) / s + cx).round().long()
    sy = ((ys - CY) / s + cy).round().long()
    ok = (sx >= 0) & (sx < S) & (sy >= 0) & (sy < S)
    out = torch.zeros_like(alpha)
    out[ok] = alpha[sy[ok], sx[ok]]
    return out, (s, CX - cx * s, CY - cy * s)


def score(R, c2w, fov, alpha):
    sil = R.silhouette(c2w, fov)
    b, B = boxof(sil), boxof(alpha)
    if b is None:
        return 0.0, None
    al2, _ = reframe(alpha, B, b, R.S)              # the picture framed onto the candidate's box
    return iou(sil, al2), b


def load_views(vdir):
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    out = []
    for fr in meta['frames']:
        a = np.asarray(Image.open(os.path.join(vdir, fr['file_path'])).convert('RGBA'))
        out.append(dict(frame=fr, alpha=torch.tensor(a[..., 3] > 127, device='cuda'),
                        fov=float(fr.get('camera_angle_x', meta['camera_angle_x']))))
    return meta, out


def real_ids(vdir, meta):
    vj = os.path.join(vdir, 'views.json')
    real = json.load(open(vj)).get('real') if os.path.exists(vj) else None
    files = [f['file_path'] for f in meta['frames']]
    return [files.index(r) for r in real] if real else [0, 1]


def check(mesh, vdir, out=None, ids=None):
    V, F = load_mesh(mesh)
    R = Renderer(V, F)
    meta, views = load_views(vdir)
    res = []
    for i in (ids if ids is not None else real_ids(vdir, meta)):
        v = views[i]
        sil = R.silhouette(np.array(v['frame']['transform_matrix']), v['fov'])
        a = v['alpha']
        res.append(dict(view=v['frame']['file_path'], iou=round(iou(sil, a), 4),
                        uncovered=round(((a & ~sil).sum() / a.sum().clamp(min=1)).item(), 4),
                        made_up=round(((sil & ~a).sum() / sil.sum().clamp(min=1)).item(), 4)))
    if out:
        json.dump(res, open(out, 'w'), indent=1)
    print('[cameras] check ' + '; '.join(f'{r["view"]}: IoU {r["iou"]:.3f}, picture uncovered {r["uncovered"]:.1%}, '
                                        f'shape outside {r["made_up"]:.1%}' for r in res), flush=True)
    return res


def fit_view(R, v, seeds=()):
    """One view's camera fitted to the shape: (IoU at the rig camera, IoU fitted, yaw, pitch, roll). seeds: extra
    starting offsets (yaw, pitch, roll) — a geometry model's reading of this view's camera."""
    c2w0 = np.array(v['frame']['transform_matrix'])
    fov = v['fov']
    base = score(R, c2w0, fov, v['alpha'])[0]
    # a plan's orientation on the sheet is unknown (nose up, down or to a side): its roll tried in quarter turns first
    rolls = (0.0, 90.0, 180.0, 270.0) if 'top' in v['frame']['file_path'] else (0.0,)
    starts = [(0.0, 0.0, r0) for r0 in rolls] + list(seeds)
    best = max(((score(R, camera(c2w0, y, p, r), fov, v['alpha'])[0], y, p, r) for y, p, r in starts), key=lambda b: b[0])
    for step, span in ((6.0, 30.0), (2.0, 6.0), (0.5, 2.0)):
        _, y0, p0, r0 = best
        for dy in np.arange(-span, span + 1e-6, step):
            for dp in np.arange(-span, span + 1e-6, step):
                for dr_ in np.arange(-min(span, 10), min(span, 10) + 1e-6, step):
                    s, _ = score(R, camera(c2w0, y0 + dy, p0 + dp, r0 + dr_), fov, v['alpha'])
                    if s > best[0]:
                        best = (s, y0 + dy, p0 + dp, r0 + dr_)
    return (base,) + best


def model_check(vdir, files):
    """A 3D vision model's own reading of the views (GEO=<geo_cameras.py json, its _geo.npz beside>): per view the
    share of its points the other views see on their object (the least, both ways) and its camera relative to the
    front. None without GEO."""
    gj = os.environ.get('GEO')
    if not gj or not os.path.exists(gj):
        return None
    import subprocess
    from image_to_3d import step_env
    subprocess.run([sys.executable, '-m', 'image_to_3d.camera.geo_eval', gj, gj[:-5]], check=True, env=step_env())
    ev = json.load(open(gj[:-5] + '_eval.json'))
    gm = json.load(open(gj))
    names = ev['views']
    out = {}
    for k, f in enumerate(gm['views']):
        n = names[k]
        vals = [v for key, v in ev['consistency'].items() if key.startswith(n + '→') or key.endswith('→' + n)]
        out[f] = dict(consistency=min(vals) if vals else None, yaw=gm['cameras'][k]['yaw'], pitch=gm['cameras'][k]['pitch'],
                      roll=gm['cameras'][k]['roll'])
    return out


def fit(mesh, vdir, odir, ids=None):
    """Every view but the main one fitted; the views copied to odir with the fitted cameras and re-framed pictures."""
    V, F = load_mesh(mesh)
    R = Renderer(V, F)
    meta, views = load_views(vdir)
    if os.path.abspath(odir) != os.path.abspath(vdir):
        if os.path.isdir(odir):
            shutil.rmtree(odir)
        shutil.copytree(vdir, odir)
    recs = {}
    mc = model_check(vdir, [f['file_path'] for f in meta['frames']])
    for idx in (ids if ids is not None else real_ids(vdir, meta)[1:]):
        v = views[idx]
        seeds = ()
        m_ = (mc or {}).get(v['frame']['file_path'])
        if m_:
            # the model's camera (OpenCV, relative to the front) as an offset from this view's rig camera: its yaw
            # beyond the rig's nominal azimuth and its pitch (sign: the model's pitch down = looking from above)
            nominal = {'view01_azim090.png': -90.0, 'view02_azim180.png': 180.0, 'view03_azim270.png': 90.0}.get(v['frame']['file_path'])
            if nominal is not None:
                dy = (m_['yaw'] - nominal + 180) % 360 - 180
                seeds = ((float(np.clip(dy, -30, 30)), float(np.clip(-m_['pitch'], -30, 30)), 0.0),)
        base, s, yaw, pitch, roll = fit_view(R, v, seeds)
        c2w0 = np.array(v['frame']['transform_matrix'])
        c2w = camera(c2w0, yaw, pitch, roll)
        meta['frames'][idx]['transform_matrix'] = c2w.tolist()
        sil = R.silhouette(c2w, v['fov'])
        p = os.path.join(odir, v['frame']['file_path'])
        im = Image.open(os.path.join(vdir, v['frame']['file_path'])).convert('RGBA')
        b, B = boxof(sil), boxof(v['alpha'])
        _, (sc, tx, ty) = reframe(v['alpha'], B, b, R.S)
        big = im.resize((round(im.width * sc), round(im.height * sc)), Image.Resampling.LANCZOS)
        canvas = Image.new('RGBA', im.size, (0, 0, 0, 0))
        canvas.paste(big, (round(tx), round(ty)))
        canvas.save(p)
        rec = dict(iou_rig=round(base, 4), iou_fit=round(s, 4), yaw=float(yaw), pitch=float(pitch), roll=float(roll),
                   reframe=dict(scale=round(float(sc), 4), dx=round(float(tx), 1), dy=round(float(ty), 1)))
        # does this view agree with the shape at all? Even at its best camera a view drawn of a different object
        # (a tail drawn twice in one view, once in another) stays far from the front's shape: it is reported and,
        # under MIN_IOU, left out of the generator's views — averaged in, it would put its parts in twice
        rec['agrees'] = bool(s >= float(os.environ.get('MIN_IOU', 0.45)))
        if m_:
            # a second, independent witness: the 3D vision model's own consistency for this view. A view is left
            # out only when both say it disagrees (the front-only shape's depth is the generator's guess)
            rec['model_consistency'] = m_['consistency']
            rec['agrees'] = rec['agrees'] or (m_['consistency'] is not None and m_['consistency'] >= 0.6)
        recs[v['frame']['file_path']] = rec
        print(f'[cameras] fit {v["frame"]["file_path"]}: IoU {base:.3f} (rig) → {s:.3f} at yaw {yaw:+.1f}°, '
              f'pitch {pitch:+.1f}°, roll {roll:+.1f}°, picture ×{sc:.3f}', flush=True)
    json.dump(meta, open(os.path.join(odir, 'transforms.json'), 'w'), indent=1)
    # views that disagree are taken out of the generator's list ('real' in views.json), the front always kept
    vj = json.load(open(os.path.join(odir, 'views.json')))
    drop = [f for f, r in recs.items() if not r['agrees']]
    if drop:
        vj['real'] = [f for f in vj['real'] if f not in drop]
        vj['dropped'] = {f: f'IoU {recs[f]["iou_fit"]:.3f} at its best camera' for f in drop}
        json.dump(vj, open(os.path.join(odir, 'views.json'), 'w'), indent=1)
        print(f'[cameras] left out (they disagree with the front view\'s shape): {vj["dropped"]}', flush=True)
    json.dump(recs, open(os.path.join(odir, 'camera_fit.json'), 'w'), indent=1)
    return recs


# ---- silhouette coherence: the views judged by each other, no generated shape involved -----------------------------

class Hull:
    """The views' visual hull on a k³ grid over the unit cube (generator frame), for silhouette coherence: with right
    cameras the hull seen through each camera fills that view's outline (a drawn object's own outline); with a wrong
    one the views carve each other away. (Silhouette coherence for camera calibration — Hernández, Schmitt & Cipolla,
    PAMI 2007 — here as a plain search over a few angles per view.)"""

    def __init__(self, views, k=128, S=256):
        g = torch.linspace(-0.55, 0.55, k, device='cuda')
        P = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
        self.W = torch.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
        self.k = k
        self.S = S
        self.alpha = [torch.nn.functional.interpolate(v['alpha'][None, None].float(), size=(S, S), mode='area')[0, 0] > 0.5
                      for v in views]
        self.fov = [v['fov'] for v in views]

    def project(self, c2w, fov):
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device='cuda')
        c = self.W @ w2c[:3, :3].T + w2c[:3, 3]
        f = (self.S / 2) / np.tan(fov / 2)
        u = (self.S / 2 + f * c[:, 0] / -c[:, 2]).long()
        v = (self.S / 2 - f * c[:, 1] / -c[:, 2]).long()
        ok = (u >= 0) & (u < self.S) & (v >= 0) & (v < self.S)
        return u.clamp(0, self.S - 1), v.clamp(0, self.S - 1), ok

    def occupancy(self, cams, ids):
        """The hull of the views ids alone (k, k, k), indexed (x, z, −y) of the render frame — none: the whole cube."""
        inside = torch.ones(len(self.W), dtype=torch.bool, device='cuda')
        for i in ids:
            u, v, ok = self.project(cams[i], self.fov[i])
            inside &= ok & self.alpha[i][v, u]
        return inside.reshape(self.k, self.k, self.k).cpu().numpy()

    def coherence(self, cams, ids):
        """Mean over the views of IoU(hull seen through the view, the view's outline). cams: c2w per view id."""
        proj = {i: self.project(cams[i], self.fov[i]) for i in ids}
        inside = torch.ones(len(self.W), dtype=torch.bool, device='cuda')
        for i in ids:
            u, v, ok = proj[i]
            inside &= ok & self.alpha[i][v, u]
        res = []
        for i in ids:
            u, v, ok = proj[i]
            m = torch.zeros(self.S, self.S, dtype=torch.bool, device='cuda')
            sel = inside & ok
            m[v[sel], u[sel]] = True
            a = self.alpha[i]
            res.append(((m & a).sum() / (m | a).sum().clamp(min=1)).item())
        return float(np.mean(res)), res


# How far each kind of view may turn from the drawn layout, and what a degree of turning costs in coherence
# (2026-10-05: unbounded, at 0.0002 / degree, two fits of the same sheet with slightly different masks scored alike
# (0.756 / 0.757) with cameras 30–60° apart — a plan view tipped 36–62°, a straight side view turned 33° — and the
# generated shapes changed with them. Straight-drawn front / rear / plan views stay near their place; a side view is
# often drawn obliquely (a paraglider's ≈ 45°) and keeps more room.) (yaw, pitch, roll) bounds in degrees, cost / degree.
CAM_LIMITS = {'rear': ((20.0, 15.0, 10.0), 0.0015), 'top': ((15.0, 15.0, 15.0), 0.0015), 'side': ((50.0, 30.0, 12.0), 0.0005),
              'front': ((20.0, 15.0, 10.0), 0.0015)}
# (10-14 cleanup) removed tests: CAM_FREE_FRONT (the front's small turns freed — the shape turned +12.7°, IoU .41–.52)
# and CAM_GAUGE (the cameras' shared turn removed — dropped: each drawing's own tilt is what matters, CAM_PRELEVEL).
# CAM_PRELEVEL=1 (user, 10-14): each drawing's own tilt set right BEFORE the 1:3 judgement, against the shared 3D axes —
# no view the reference. A drawing alone gives its in-picture tilt (roll): front, rear and plan by their mirror axis
# (the angle whose mirror image overlaps the outline most), the side by its outline's long axis; the camera roll found
# that lays the 3D axis (height for front / rear, length for plan / side) on that line. And a mirror-symmetric drawing
# (mirror IoU ≥ PL_SYM) is itself the proof the camera stood on the mirror plane: its yaw is 0, only its pitch (which a
# left–right mirror cannot tell) left to the fit; the side (no mirror) keeps the whole small-turn fit from its roll.
# Anchored on the symmetric views, the object cannot turn as a whole (fixed front: +15°, freed front: +12.7°).
CAM_PRELEVEL = os.environ.get('CAM_PRELEVEL', '1') == '1'   # confirmed default (user, 10-14)
# the small-turn fit's penalty tied to the evidence (fit_coherent, 10-18): the evidence for a view's small turns is the
# other views that constrain it — those standing 30–150° from it (a rear on the front's axis does not). CAM_LIMITS'
# costs were set on four-view sheets (front, side, rear, plan: the front and rear constrained by 2, the side and plan by
# 3 — CAM_NREF); a view with fewer pays the cost × CAM_NREF / n, one with fewer than 2 is not fitted at all (one picture
# against one: turning the side toward the front only makes two outlines agree — 10-18 owl front + side: +40° under a
# best-coherence rule, the side's whole bound; the fixed cost per degree for every view before it was taken out 10-18)
CAM_NREF = {'front': 2, 'rear': 2, 'side': 3, 'top': 3}


def constraining(c2w, i, ids):
    """How many of the other views stand 30–150° from view i (their viewing directions) — the ones that pin its turns."""
    d = lambda k: c2w[k][:3, 2] / np.linalg.norm(c2w[k][:3, 2])
    return sum(1 for k in ids if k != i and abs(float(d(k) @ d(i))) < np.cos(np.radians(30)))
PL_SYM = float(os.environ.get('PL_SYM', '0.8'))


def drawing_tilt(alpha, kind):
    """A drawing's own axis: (line angle in image degrees, mirror IoU or None). front / rear ('mirror'): the mirror axis
    (−15…15° from the picture's vertical, through the outline's centre); side: the outline's long axis (PCA);
    plan: the mirror axis near the vertical OR near the horizontal, the better — a plan is drawn nose up or nose
    sideways (10-14: a shuttle's sideways plan searched only near the vertical hit the ±15° limit and got a false 15°
    roll on top of the 1:3 turn of 90°). The angle returned for a sideways plan is the axis turned by 90° (near the
    vertical again): the 90° itself is the 1:3 judgement's turn, only the small rest is the drawing's tilt."""
    if kind == 'plan':
        l0, i0 = drawing_tilt(alpha, 'mirror')
        l1, i1 = drawing_tilt(np.rot90(np.asarray(alpha, bool)), 'mirror')
        return (l1, i1) if i1 > i0 else (l0, i0)
    from scipy import ndimage
    a = np.asarray(alpha, bool)
    k = max(1, a.shape[0] // 256)
    a = a[::k, ::k]
    ys, xs = np.nonzero(a)
    if kind == 'side':
        P = np.stack([xs, -ys], 1).astype(float)
        P -= P.mean(0)
        ev, vec = np.linalg.eigh(P.T @ P)
        v = vec[:, -1]
        return float(np.degrees(np.arctan2(v[1], v[0]))) % 180, None
    cy, cx = ys.mean(), xs.mean()
    # (10-14) the axis's place searched too (the centroid leans with any one-sided piece), the outline widened 2 px
    # (a wire 1–2 px wide hardly overlaps its mirror image and pulled the front's mirror IoU to 0.62)
    aw = ndimage.binary_dilation(a, iterations=2).astype(float)
    sh = ndimage.shift(aw, (a.shape[0] / 2 - cy, a.shape[1] / 2 - cx), order=1)
    best = (-1.0, 0.0, 0)

    def iou_at(phi, dx):
        rr = ndimage.rotate(sh, phi, reshape=False, order=1) > 0.5
        rr = np.roll(rr, dx, axis=1)
        m = rr[:, ::-1]
        return (rr & m).sum() / max((rr | m).sum(), 1)
    for phi in np.arange(-15, 15.01, 1.0):
        for dx in range(-20, 21, 2):
            v_ = iou_at(phi, dx)
            if v_ > best[0]:
                best = (v_, phi, dx)
    for phi in np.arange(best[1] - 1, best[1] + 1.001, 0.1):
        for dx in range(best[2] - 2, best[2] + 3):
            v_ = iou_at(phi, dx)
            if v_ > best[0]:
                best = (v_, phi, dx)
    # the mirror axis is the picture's vertical turned by −phi (the drawing rotated by phi stands it upright)
    return float(90.0 - best[1]) % 180, float(best[0])


def roll_for(c2w0, fov, axis, line_deg, S=512):
    """The camera roll (−15…15°) that lays the 3D axis's projection on the drawing's line (angles mod 180)."""
    best = (1e9, 0.0)
    for r in np.arange(-15, 15.001, 0.1):
        c = camera(c2w0, 0.0, 0.0, r)
        e = _to_px(c, fov, np.stack([-0.3 * axis, 0.3 * axis]), S)
        d = e[1] - e[0]
        ang = np.degrees(np.arctan2(-d[1], d[0])) % 180
        diff = abs((ang - line_deg + 90) % 180 - 90)
        if diff < best[0]:
            best = (diff, float(r))
    return best[1], best[0]


# ---- the views' quarter turns: the four views judged together on one 3D frame ------------------------------------
# (2026-10-06/07) The plan's turn was first chosen by silhouette coherence alone — a biplane's plan is about the same
# outline nose-up and nose-down (two broad wings) and it was read upside down from stage 1 on — then by the side view
# against the plan, then by the plan against the other three with their cameras taken as given: one view judged, the
# rest assumed. Here every view's turn is judged with every other's (the user's design, 10-07): the front (the view the
# user named the front: it defines the frame, nose toward −y) stays; the side, rear and plan each take a quarter turn
# (0/90/180/270 — never a mirror), and each combination is scored by how the six pairs of views agree. A view puts what
# it shows on the render frame's three axes (x width, y length, z height), each cut in PLAN_BINS: (a) the two axes it
# sees, from where its pixels fall along each axis drawn into it; (b) the axis along its line of sight, from the hull
# of the views OUTSIDE the pair being compared (neither of the two places itself): the ray's first stretch inside that
# hull is the range its surface can be at — the hull holds the object, so the range is sure — the pixel spread over
# the bins it covers, the wider the less it counts (an uncertain depth is not entered as a fact), times PLAN_AUX_W:
# (b) assists, (a) leads. A pair agrees bin by bin (DINOv3 patch features less their mean over all the views' object
# patches: what every patch shares says nothing about where it is); an axis counts by how much both views put on it
# and how sure that is; which pairs share which axes follows from the cameras, not from weights picked by hand.
# Silhouette coherence assists: it drops combinations whose hull falls apart (PLAN_COH_DROP below the best) and
# settles a near tie (PLAN_MARGIN). The small turns are fitted after (coherence), and the combinations scored again
# at the fitted cameras as a check (recorded, not acted on).

AXES = np.eye(3)
AXIS_NAME = ('x 폭', 'y 길이', 'z 높이')


def _dino_patches(vdir, views, ids, S=512, P=16):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(paths.DINO).to('cuda').eval()
    g = S // P
    out = {}
    for i in ids:
        a = np.asarray(Image.open(os.path.join(vdir, views[i]['frame']['file_path'])).convert('RGBA').resize((S, S)))
        al = a[..., 3:4].astype(np.float32) / 255
        rgb = a[..., :3] * al + 200 * (1 - al)
        x = torch.tensor(rgb / 255, dtype=torch.float32, device='cuda')
        x = (x - torch.tensor([0.485, 0.456, 0.406], device='cuda')) / torch.tensor([0.229, 0.224, 0.225], device='cuda')
        with torch.no_grad():
            f = model(pixel_values=x.permute(2, 0, 1)[None]).last_hidden_state[0, -g * g:].float()
        f = torch.nn.functional.normalize(f, dim=1).cpu().numpy()
        m = (a[..., 3].reshape(g, P, g, P).mean((1, 3)) > 127).reshape(-1)
        out[i] = (f, m)
    del model
    torch.cuda.empty_cache()
    mu = np.concatenate([f[m] for f, m in out.values()]).mean(0)
    idx = np.arange(g * g)
    pc = np.stack([(idx % g + 0.5) * P, (idx // g + 0.5) * P], 1)
    return {i: (f - mu, m) for i, (f, m) in out.items()}, pc, S


def _to_px(c2w, fov, W, S):
    w2c = np.linalg.inv(c2w)
    c = W @ w2c[:3, :3].T + w2c[:3, 3]
    fl = (S / 2) / np.tan(fov / 2)
    return np.stack([S / 2 + fl * c[:, 0] / -c[:, 2], S / 2 - fl * c[:, 1] / -c[:, 2]], 1)


def _view_axes(c2w, fov, pc, S):
    """(a): each patch's place (−0.5…0.5) along the axes the view sees; the axis along its line of sight."""
    ends = [_to_px(c2w, fov, np.array([-0.5 * e, 0.5 * e]), S) for e in AXES]
    L = np.array([np.linalg.norm(b - a) for a, b in ends])
    pos = {}
    for A in range(3):
        if L[A] >= 0.35 * L.max():
            a_, b_ = ends[A]
            d = b_ - a_
            pos[A] = ((pc - a_) @ d) / (d @ d) - 0.5
    return pos, int(np.argmin(L))


def _depth_range(occ, c2w, fov, pc, S, A, n=320):
    """(b): along each patch's ray, the first stretch inside the hull occ, as a range on axis A (lo, hi; nan: missed)."""
    k = occ.shape[0]
    o = c2w[:3, 3]
    fl = (S / 2) / np.tan(fov / 2)
    dc = np.stack([(pc[:, 0] - S / 2) / fl, -(pc[:, 1] - S / 2) / fl, -np.ones(len(pc))], 1)
    dw = dc @ c2w[:3, :3].T
    dw /= np.linalg.norm(dw, axis=1, keepdims=True)
    dist = np.linalg.norm(o)
    ts = np.linspace(dist - 1.0, dist + 1.0, n)
    pts = o + dw[:, None, :] * ts[None, :, None]
    ix = np.round((np.stack([pts[..., 0], pts[..., 2], -pts[..., 1]], -1) + 0.55) / 1.1 * (k - 1)).astype(int)
    ok = ((ix >= 0) & (ix < k)).all(-1)
    ix = np.clip(ix, 0, k - 1)
    hit = occ[ix[..., 0], ix[..., 1], ix[..., 2]] & ok
    any_ = hit.any(1)
    first = hit.argmax(1)
    miss = ~hit & (np.arange(n)[None] >= first[:, None])
    end = np.where(miss.any(1), miss.argmax(1), n) - 1
    r = np.arange(len(pc))
    a0, a1 = pts[r, first] @ AXES[A], pts[r, end] @ AXES[A]
    lo, hi = np.minimum(a0, a1), np.maximum(a0, a1)
    return np.where(any_, lo, np.nan), np.where(any_, hi, np.nan)


def _bins_a(fe, p, S, c2w, fov, nb):
    """(a): the axes the view sees → F (3, nb, D) weighted sums, Wt (3, nb); its line-of-sight axis; y per patch."""
    F = np.zeros((3, nb, fe.shape[1]))
    Wt = np.zeros((3, nb))
    pos, dA = _view_axes(c2w, fov, p, S)
    for A, t in pos.items():
        b = np.clip(((t + 0.5) * nb).astype(int), 0, nb - 1)
        np.add.at(F[A], b, fe)
        np.add.at(Wt[A], b, 1.0)
    return F, Wt, dA, pos.get(1)


def _bins_b(fe, p, S, c2w, fov, occ, A, nb, aux):
    """(b): the line-of-sight axis A from the hull occ → F (nb, D), Wt (nb); per patch the range's middle and how sure."""
    lo, hi = _depth_range(occ, c2w, fov, p, S, A)
    good = np.isfinite(lo)
    e = np.linspace(-0.5, 0.5, nb + 1)
    span = np.where(good, np.maximum(hi - lo, 1.1 / occ.shape[0]), 1.0)          # a ray that missed: weight 0
    ov = np.clip(np.minimum(np.nan_to_num(hi)[:, None], e[None, 1:]) - np.maximum(np.nan_to_num(lo)[:, None], e[None, :-1]), 0, None)
    ov[~good] = 0
    thin = good & (ov.sum(1) == 0)                                               # a point-like range: its own bin
    if thin.any():
        ov[thin, np.clip(((lo[thin] + 0.5) * nb).astype(int), 0, nb - 1)] = span[thin]
    conf = np.where(good, np.minimum(1.0, (1.0 / nb) / span), 0.0)
    w = aux * conf[:, None] * ov / span[:, None]
    return w.T @ fe, w.sum(0), np.where(good, (lo + hi) / 2, np.nan), conf


def _pair(Fi, Wi, ni, Fj, Wj, nj):
    """Two views' agreement on the axes they share: per axis the bins' cosine weighted by both views' share in the bin;
    the axis by that overlap and how sure both are on it (weight per patch). → score, weight, per axis"""
    num, den, per = 0.0, 0.0, {}
    for A in range(3):
        si, sj = Wi[A].sum(), Wj[A].sum()
        if si <= 1e-9 or sj <= 1e-9:
            continue
        n_, d_ = 0.0, 0.0
        for b in range(Wi.shape[1]):
            if Wi[A, b] <= 1e-9 or Wj[A, b] <= 1e-9:
                continue
            a, c = Fi[A, b] / Wi[A, b], Fj[A, b] / Wj[A, b]
            w = np.sqrt(Wi[A, b] / si * Wj[A, b] / sj)
            n_ += w * float(a @ c / (np.linalg.norm(a) * np.linalg.norm(c) + 1e-9))
            d_ += w
        if d_ <= 0:
            continue
        wA = d_ * np.sqrt(si / ni * sj / nj)
        per[AXIS_NAME[A]] = round(float(n_ / d_), 4)
        num += wA * n_ / d_
        den += wA
    return (num / den if den > 0 else None), den, per


def joint_turns(vdir, views, ids, c2w0, H, base=None, feats=None, rolls=(0.0, 90.0, 180.0, 270.0)):
    """Every combination of the views' quarter turns (the front fixed) scored by the six pairs on the shared 3D bins;
    base: small turns (yaw, pitch, roll about the quarter turn) per view, as fitted (the check after the fit).
    → combinations best first [(turns, joint, weight, coherence, pairs)], the features, what the picture needs"""
    nb = int(os.environ.get('PLAN_BINS', '10'))
    aux = float(os.environ.get('PLAN_AUX_W', '0.5'))
    if feats is None:
        feats = _dino_patches(vdir, views, ids)
    fd, pc, S = feats
    base = base or {i: (0.0, 0.0, 0.0) for i in ids}
    cand = {i: ((0.0,) if k == 0 else rolls) for k, i in enumerate(ids)}

    def cam(i, r):
        y, p, d = base[i]
        return camera(c2w0[i], y, p, d + r)

    A_, occs = {}, {}
    for i in ids:
        fe, m = fd[i]
        for r in cand[i]:
            A_[i, r] = _bins_a(fe[m], pc[m], S, cam(i, r), views[i]['fov'], nb)

    def occ(hull):                                   # hull: ((view, turn), …)
        if hull not in occs:
            occs[hull] = H.occupancy({h: cam(h, r) for h, r in hull}, [h for h, _ in hull])
        return occs[hull]

    B_ = {}

    def bins(i, ri, hull):
        """view i at turn ri with (b) from the hull of the views in hull"""
        F, Wt, dA, _ = A_[i, ri]
        if not hull:
            return F, Wt
        key = (i, ri, hull)
        if key not in B_:
            fe, m = fd[i]
            B_[key] = _bins_b(fe[m], pc[m], S, cam(i, ri), views[i]['fov'], occ(hull), dA, nb, aux)[:2]
        Fb, Wb = B_[key]
        F, Wt = F.copy(), Wt.copy()
        F[dA] += Fb
        Wt[dA] += Wb
        return F, Wt

    npatch = {i: int(fd[i][1].sum()) for i in ids}
    rows = []
    for combo in itertools.product(*(cand[i] for i in ids)):
        t = dict(zip(ids, combo))
        num, den, pairs = 0.0, 0.0, {}
        for i, j in itertools.combinations(ids, 2):
            hull = tuple((h, t[h]) for h in ids if h not in (i, j))
            Fi, Wi = bins(i, t[i], hull)
            Fj, Wj = bins(j, t[j], hull)
            s, w, per = _pair(Fi, Wi, npatch[i], Fj, Wj, npatch[j])
            if s is None:
                continue
            pairs[f'{_role(views, i)}–{_role(views, j)}'] = dict(score=round(float(s), 4), weight=round(float(w), 4), axes=per)
            num += w * s
            den += w
        coh = float(H.coherence({i: cam(i, t[i]) for i in ids}, ids)[0])
        rows.append(dict(turns={_role(views, i): t[i] for i in ids}, turn_ids=t, joint=round(float(num / den), 4) if den else None,
                         weight=round(float(den), 4), coherence=round(coh, 4), pairs=pairs))
    rows.sort(key=lambda r: -(r['joint'] if r['joint'] is not None else -9))
    return rows, feats, dict(cam=cam, bins_a=A_, occ=occ, nb=nb, aux=aux)


# ---- structure evidence: how what is in each place spreads across the three planes -------------------------------
# (user, 10-07) Scores of what the views LOOK like could not tell a biplane's nose from its tail (wings at both ends).
# A person reads it from structure: flat and short at one end, upright and paired at the other — not a rule written
# in, but how the object spreads in each place. Here every view puts its object pixels on the planes of the render
# frame (xy, yz, xz) on a PLAN_GRID² grid: its own plane directly (a); the two planes holding its line-of-sight axis
# from the hull of the views outside the pair compared (b, as for the features: a range spread over the cells it
# covers, the wider the less it counts, times PLAN_AUX_W). Two views agree on a plane when, row by row in both
# directions, what is in a row spreads alike across it (wide and thin, narrow and tall, two apart …: each row counts
# alike, however much is in it, so a broad wing does not drown a fin) and the rows hold alike (the profile along each
# axis). Each plane counts by how sure both views are on it. Nothing is named: flat or upright is what the spreads say.

def _alpha_px(views, i, R, S):
    a = torch.nn.functional.interpolate(views[i]['alpha'][None, None].float(), size=(R, R), mode='area')[0, 0] > 0.5
    m = a.cpu().numpy().reshape(-1)
    k = np.arange(R * R)
    pc = np.stack([(k % R + 0.5) * S / R, (k // R + 0.5) * S / R], 1)
    return pc[m]


def _struct_a(p, S, c2w, fov, G):
    """(a): the view's own plane → {plane: (weights, counts)}, its line-of-sight axis, place per axis"""
    pos, dA = _view_axes(c2w, fov, p, S)
    out = {}
    if len(pos) == 2:
        A1, A2 = sorted(pos)
        g1 = np.clip(((pos[A1] + 0.5) * G).astype(int), 0, G - 1)
        g2 = np.clip(((pos[A2] + 0.5) * G).astype(int), 0, G - 1)
        M = np.zeros((G, G))
        np.add.at(M, (g1, g2), 1.0)
        out[(A1, A2)] = (M, M.copy())
    return out, dA, pos


def _struct_b(p, S, c2w, fov, occ, dA, pos, G, aux):
    """(b): the planes holding the line-of-sight axis, from the hull occ"""
    lo, hi = _depth_range(occ, c2w, fov, p, S, dA)
    good = np.isfinite(lo)
    e = np.linspace(-0.5, 0.5, G + 1)
    span = np.where(good, np.maximum(hi - lo, 1.1 / occ.shape[0]), 1.0)
    ov = np.clip(np.minimum(np.nan_to_num(hi)[:, None], e[None, 1:]) - np.maximum(np.nan_to_num(lo)[:, None], e[None, :-1]), 0, None)
    ov[~good] = 0
    thin = good & (ov.sum(1) == 0)
    if thin.any():
        ov[thin, np.clip(((lo[thin] + 0.5) * G).astype(int), 0, G - 1)] = span[thin]
    frac = ov / span[:, None]
    conf = np.where(good, np.minimum(1.0, (1.0 / G) / span), 0.0)
    w = aux * conf[:, None] * frac
    out = {}
    for A, t in pos.items():
        gA = np.clip(((t + 0.5) * G).astype(int), 0, G - 1)
        M, C = np.zeros((G, G)), np.zeros((G, G))
        if A < dA:
            np.add.at(M, gA, w)
            np.add.at(C, gA, frac)
            out[(A, dA)] = (M, C)
        else:
            np.add.at(M.T, gA, w)
            np.add.at(C.T, gA, frac)
            out[(dA, A)] = (M, C)
    return out


def _plane_agree(Mi, Ci, Mj, Cj, sigma=0.7):
    """Two views' spreads on one plane: row by row in both directions (each row alike) and the profiles. → score, weight"""
    from scipy.ndimage import gaussian_filter
    si, sj = Mi.sum(), Mj.sum()
    if si <= 1e-9 or sj <= 1e-9:
        return None, 0.0
    Bi, Bj = gaussian_filter(Mi, sigma), gaussian_filter(Mj, sigma)      # the cameras' fit's slack
    parts = []
    for X, Y, Xc, Yc in ((Bi, Bj, Ci, Cj), (Bi.T, Bj.T, Ci.T, Cj.T)):
        ri, rj = X.sum(1), Y.sum(1)
        ci = np.where(Xc.sum(1) > 1e-9, X.sum(1) / np.maximum(Xc.sum(1), 1e-9), 0.0) if Xc is Ci else None
        rows = (ri > 1e-6 * si) & (rj > 1e-6 * sj)
        if rows.sum() == 0:
            return 0.0, 0.0
        inter = np.minimum(X[rows] / ri[rows, None], Y[rows] / rj[rows, None]).sum(1)
        wi = np.clip((X.sum(1) / np.maximum(Xc.sum(1), 1e-9))[rows], 0, 1)
        wj = np.clip((Y.sum(1) / np.maximum(Yc.sum(1), 1e-9))[rows], 0, 1)
        w = np.sqrt(wi * wj)
        parts.append(float((w * inter).sum() / max(w.sum(), 1e-9)))
        parts.append(float(np.minimum(ri / ri.sum(), rj / rj.sum()).sum()))
    weight = float(np.sqrt(min(1.0, si / max(Ci.sum(), 1e-9)) * min(1.0, sj / max(Cj.sum(), 1e-9))))
    return float(np.mean(parts)), weight


PLANE_NAME = {(0, 1): 'xy', (1, 2): 'yz', (0, 2): 'xz'}


def _hull_planes(occ, G):
    """The structure the other views make together (their hull) seen along each axis: per plane cell the share of its
    columns that hold anything (rows / columns as the views' maps: xy rows x cols y, yz rows y cols z, xz rows x cols z)"""
    k = occ.shape[0]
    cg = np.linspace(-0.55, 0.55, k)
    gb = np.floor((cg + 0.5) * G).astype(int)
    inb = (gb >= 0) & (gb < G)
    xy = occ.any(1)[:, ::-1]                     # occ is (x, z, −y): over z → (x, −y) → (x, y)
    yz = occ.any(0).T[::-1]                      # over x → (z, −y) → (−y, z) → (y, z)
    xz = occ.any(2)                              # over y → (x, z)
    out = {}
    for pl, P in (((0, 1), xy), ((1, 2), yz), ((0, 2), xz)):
        M, N = np.zeros((G, G)), np.zeros((G, G))
        r_, c_ = np.meshgrid(np.arange(k), np.arange(k), indexing='ij')
        ok = inb[r_] & inb[c_]
        np.add.at(M, (gb[r_[ok]], gb[c_[ok]]), P[ok].astype(float))
        np.add.at(N, (gb[r_[ok]], gb[c_[ok]]), 1.0)
        F = M / np.maximum(N, 1)
        out[pl] = (F, F.copy())
    return out


def _asym(M):
    """What is on one side of the x = 0 plane and not mirrored on the other (rows of an xz map are x)"""
    return np.clip(M - M[::-1], 0, None)


def one_vs_three(vdir, views, ids, c2w0, H, base=None, rolls=(0.0, 90.0, 180.0, 270.0)):
    """(user, 10-07) Each view at each quarter turn against ONE structure: the one the other views make together (their
    hull — each view in it fixes the axes it sees: the front and rear width and height, the side length and height,
    the plan length and width), not pair by pair. One score per view and turn: how its spreads on the three planes
    agree with that structure's (_plane_agree, row by row, each row alike). Weighted by what each view tells strongly:
    its own plane (seen directly) counts fully, the planes along its line of sight only as far as their depth ranges
    are sure (PLAN_AUX_W × range); a view whose own plane is the xz (front, rear) adds what it shows on one side and not
    the other (left–right asymmetry), counted by how much of it there is. → {turn tuple: {view: (score, parts)}}"""
    # (10-07, biplane: 96 px / 16 cells 22 s for both judgings, 144 / 24 52 s — 2:13 → 2:44 for the whole fit; the
    # finer kept as the default while the samples are few)
    G = int(os.environ.get('PLAN_GRID', '24'))
    R = int(os.environ.get('PLAN_PX', '144'))
    aux = float(os.environ.get('PLAN_AUX_W', '0.5'))
    sig = 0.7 * G / 16                         # the cameras' slack kept at one size (0.044 of the cube) at any grid
    S = 512
    base = base or {i: (0.0, 0.0, 0.0) for i in ids}
    cand = {i: ((0.0,) if k == 0 else rolls) for k, i in enumerate(ids)}
    px = {i: _alpha_px(views, i, R, S) for i in ids}

    def cam(i, r):
        y, p, d = base[i]
        return camera(c2w0[i], y, p, d + r)

    A_ = {(i, r): _struct_a(px[i], S, cam(i, r), views[i]['fov'], G) for i in ids for r in cand[i]}
    hulls, scores = {}, {}

    def structure(others):                    # others: ((view, turn), …)
        if others not in hulls:
            occ = H.occupancy({h: cam(h, r) for h, r in others}, [h for h, _ in others])
            hulls[others] = (occ, _hull_planes(occ, G))
        return hulls[others]

    def judge_view(v, rv, others):
        key = (v, rv, others)
        if key in scores:
            return scores[key]
        occ, pred = structure(others)
        own, dA, pos = A_[v, rv]
        mine = dict(own)
        for pl, mc in _struct_b(px[v], S, cam(v, rv), views[v]['fov'], occ, dA, pos, G, aux).items():
            mine[pl] = (mine[pl][0] + mc[0], mine[pl][1] + mc[1]) if pl in mine else mc
        parts, num, den = {}, 0.0, 0.0
        for pl in PLANE_NAME:
            if pl not in mine:
                continue
            sc_, w_ = _plane_agree(*mine[pl], *pred[pl], sigma=sig)
            if sc_ is not None and w_ > 0:
                parts[PLANE_NAME[pl]] = (round(sc_, 4), round(w_, 3))
                num += w_ * sc_
                den += w_
        if (0, 2) in own:                      # front / rear: left–right asymmetry
            Mv, Mp = own[(0, 2)][0], pred[(0, 2)][0]
            av, ap = _asym(Mv), _asym(Mp)
            if av.sum() > 0 and ap.sum() > 0:
                sc_, _ = _plane_agree(av, av, ap, ap, sigma=sig)
                w_ = float(np.sqrt(av.sum() / Mv.sum() * ap.sum() / max(Mp.sum(), 1e-9)))
                if sc_ is not None and w_ > 0:
                    parts['좌우 비대칭'] = (round(sc_, 4), round(w_, 3))
                    num += w_ * sc_
                    den += w_
        scores[key] = (round(num / den, 4) if den else None, parts)
        return scores[key]

    res = {}
    for combo in itertools.product(*(cand[i] for i in ids)):
        t = dict(zip(ids, combo))
        res[combo] = {v: judge_view(v, t[v], tuple((h, t[h]) for h in ids if h != v)) for v in ids}
    return res, dict(cam=cam, A=A_, structure=structure, G=G, cand=cand)


def choose_1v3(rows, ids, table):
    """Each view's turn judged by its own 1:3 score: a combination stands when every view (the front aside) scores best
    at its turn with the others' turns as they are; of those (silhouette coherence leaving out combinations whose hull
    falls apart), the highest mean. A view whose turn wins by less than PLAN_MARGIN is flagged; of near-equal
    combinations the features (DINOv3 joint) then decide."""
    drop = float(os.environ.get('PLAN_COH_DROP', '0.15'))
    tie = float(os.environ.get('PLAN_MARGIN', '0.02'))
    judged = ids[1:]
    for r in rows:
        t = r['turn_ids']
        margins, axis_m = {}, {}
        for v in judged:
            mine = table[tuple(t[i] for i in ids)][v][0]
            alt = [table[tuple((rr if i == v else t[i]) for i in ids)][v][0] for rr in (0.0, 90.0, 180.0, 270.0) if rr != t[v]]
            alt = [a for a in alt if a is not None]
            margins[v] = round(mine - max(alt), 4) if mine is not None and alt else None
            # (10-26) the axis alone: against the two turns a quarter away (its half-turn partner left out) — a plan's
            # nose-left or nose-right can stay unsure while which way its length lies is not (the ship: 90° 0.824,
            # 270° 0.821, 0° nowhere near)
            perp = [table[tuple((rr if i == v else t[i]) for i in ids)][v][0] for rr in ((t[v] + 90) % 360, (t[v] + 270) % 360)]
            perp = [a for a in perp if a is not None]
            axis_m[v] = round(mine - max(perp), 4) if mine is not None and perp else None
        r['margins'] = margins
        r['axis_margins'] = axis_m
        r['stands'] = all(m is not None and m > 0 for m in margins.values())
    best_coh = max(r['coherence'] for r in rows)
    ok = [r for r in rows if r['score'] is not None and r['coherence'] >= best_coh - drop]
    pool = sorted([r for r in ok if r['stands']] or ok, key=lambda r: -r['score'])
    first = pool[0]
    mins = [m for m in first['margins'].values() if m is not None]
    unsure = bool(mins and min(mins) < tie)
    if unsure:
        first = max((r for r in pool if r['score'] >= pool[0]['score'] - tie), key=lambda r: r['joint'] if r['joint'] is not None else -9)
    return first, dict(standing=sum(r["stands"] for r in ok), kept=len(ok), of=len(rows), unsure=unsure,
                       margin=min(mins) if mins else None, coherence_drop=drop, tie=tie)


def picture_1v3(path, vdir, views, ids, rows, chosen, info, draw):
    """For each judged view: the structure the other three make, seen in that view's plane (prediction), beside the
    view itself — under the chosen turns and the runner-up; the scores under it."""
    from PIL import ImageDraw
    font = lambda n=14: label_font(n)
    T, G = 140, draw['G']
    orient = {(0, 1): lambda M: M.T, (1, 2): lambda M: M.T[::-1], (0, 2): lambda M: M.T[::-1]}

    def tile(M, col):
        img = np.zeros((G, G, 3))
        if M.sum() > 0:
            v = np.clip(M / max(np.percentile(M[M > 0], 95), 1e-9), 0, 1)
            img = v[..., None] * np.array(col)[None, None]
        return Image.fromarray((img * 255).astype(np.uint8)).resize((T, T), Image.NEAREST)

    second = next((r for r in rows if r is not chosen), None)
    blocks = [('선택', chosen)] + ([('2위', second)] if second else [])
    judged = ids[1:]
    W = 16 + len(judged) * (3 * T + 28)
    lines = []
    for k, r in enumerate(rows[:8]):
        tt = ', '.join(f'{v} {a:.0f}°' for v, a in r['turns'].items() if v != '정면')
        lines.append(f'{k + 1}. {tt} — 1:3 평균 {r["score"]} ' + ' '.join(f'{_role(views, v)} {r["per_view"][v]}' for v in judged)
                     + f' · {"성립" if r["stands"] else "불성립"} · DINO {r["joint"]} · 실루엣 {r["coherence"]}' + ('  ← 선택' if r is chosen else ''))
    lines.append('선택 조합 시점별 여유(자기 방향 − 다른 돌림 최고): ' + ', '.join(f'{_role(views, v)} {m}' for v, m in chosen['margins'].items()))
    lines.append('선택 조합 시점별 평면 점수: ' + ' | '.join(f'{_role(views, v)} {chosen["parts"][v]}' for v in judged))
    lines.append(f'성립 조합 {info["standing"]}/{info["kept"]} (실루엣 제외 {info["of"] - info["kept"]}/{info["of"]})'
                 + ('; 여유가 작아 DINO로 가름(불확실)' if info['unsure'] else ''))
    if info.get('after_fit'):
        lines.append('보정 후 재확인: ' + info['after_fit'])
    H_ = 40 + len(blocks) * (26 + T + 30) + 19 * len(lines) + 10
    img = Image.new('RGB', (max(W, 1200), H_), (22, 22, 24))
    d = ImageDraw.Draw(img)
    d.text((8, 8), '시점 방향 — 1:3: 나머지 세 시점이 함께 만든 구조(예측, 주황) 대 그 시점(파랑) — 톱뷰 머리 위 · 측면 머리 왼쪽 · 후면 위가 위',
           font=font(15), fill='white')
    y = 40
    for lab, r in blocks:
        t = r['turn_ids']
        d.text((8, y), f'{lab}: ' + ', '.join(f'{_role(views, i)} {t[i]:.0f}°' for i in ids), font=font(14), fill='yellow')
        y += 26
        for k, v in enumerate(judged):
            own, _, _ = draw['A'][v, t[v]]
            pl = next(iter(own), None)
            if pl is None:
                continue
            occ, pred = draw['structure'](tuple((h, t[h]) for h in ids if h != v))
            full = {(0, 1): occ.any(1)[:, ::-1], (1, 2): occ.any(0).T[::-1], (0, 2): occ.any(2)}[pl].astype(float)
            x0 = 8 + k * (3 * T + 28)
            img.paste(tile(orient[pl](full), (1.0, 0.75, 0.35)), (x0, y + 18))
            img.paste(tile(orient[pl](pred[pl][0]), (1.0, 0.6, 0.2)), (x0 + T + 4, y + 18))
            img.paste(tile(orient[pl](own[pl][0]), (0.4, 0.6, 1.0)), (x0 + 2 * T + 8, y + 18))
            d.text((x0, y), f'{_role(views, v)} ({PLANE_NAME[pl]}): 예측 헐{occ.shape[0]} | 예측 {G}구간 | 실제  {r["per_view"][v]}',
                   font=font(12), fill=(230, 230, 230))
        y += T + 30
    for t_ in lines:
        d.text((8, y), t_, font=font(12), fill=(220, 220, 220))
        y += 19
    img.save(path)


def _role(views, i):
    f = views[i]['frame']['file_path']
    return '톱뷰' if 'top' in f else '후면' if 'azim180' in f else '측면' if ('azim090' in f or 'azim270' in f) else '정면'


def plan_turn_picture(path, vdir, views, ids, rows, chosen, info, feats, aux_):
    """Each view tinted by where its patches fall along the length (nose −y red → tail +y blue; faint: unsure) under
    the chosen turns and under the runner-up; the best combinations' scores under it."""
    from PIL import ImageDraw
    font = lambda n=15: label_font(n)
    T, P = 260, 16
    fd, pc, S = feats
    nb, aux = aux_['nb'], aux_['aux']

    def tint(i, combo):
        t = combo['turn_ids']
        fe, m = fd[i]
        c2w = aux_['cam'](i, t[i])
        _, _, dA, y = aux_['bins_a'][i, t[i]]
        sure = np.ones(int(m.sum()))
        if y is None:
            hull = tuple((h, t[h]) for h in ids if h != i)
            _, _, y, sure = _bins_b(fe[m], pc[m], S, c2w, views[i]['fov'], aux_['occ'](hull), 1, nb, aux)
        a = Image.open(os.path.join(vdir, views[i]['frame']['file_path'])).convert('RGBA').resize((S, S))
        im = Image.new('RGBA', (S, S), (40, 40, 44, 255))
        im.alpha_composite(a)
        ov = Image.new('RGBA', (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        for (x, y_), yy, s in zip(pc[m], y, sure):
            if np.isfinite(yy) and s > 0:
                u = float(np.clip(yy + 0.5, 0, 1))
                col = (int(230 * (1 - u) + 50 * u), int(60 * (1 - u) + 110 * u), int(60 * (1 - u) + 235 * u))
                d.rectangle([x - P / 2, y_ - P / 2, x + P / 2 - 1, y_ + P / 2 - 1], fill=col + (int(40 + 150 * min(1.0, s * 3)),))
        im.alpha_composite(ov)
        return im.convert('RGB').resize((T, T))

    second = next((r for r in rows if r is not chosen), None)
    show = [('선택', chosen)] + ([('2위', second)] if second else [])
    lines = []
    for k, r in enumerate(rows[:8]):
        tt = ', '.join(f'{v} {a:.0f}°' for v, a in r['turns'].items() if v != '정면')
        lines.append(f'{k + 1}. {tt} — 공동 {r["joint"]} · 실루엣 {r["coherence"]}' + ('  ← 선택' if r is chosen else ''))
    lines.append('선택 조합 짝별: ' + ' | '.join(f'{p} {v["score"]}(w {v["weight"]})' for p, v in chosen['pairs'].items()))
    lines.append(f'1·2위 차이 {info["margin"]}' + ('  — 차이가 작아 실루엣으로 가름(불확실)' if info['unsure'] else '')
                 + f'; 실루엣이 최고보다 {info["coherence_drop"]} 넘게 낮은 조합 제외: {info["of"] - info["kept"]}/{info["of"]}')
    if info.get('after_fit'):
        lines.append('보정 후 재확인: ' + info['after_fit'])
    W = len(ids) * (T + 8) + 16
    img = Image.new('RGB', (W, 44 + len(show) * (T + 40) + 21 * len(lines) + 10), (22, 22, 24))
    d = ImageDraw.Draw(img)
    d.text((8, 8), '시점 방향 — 4뷰 공동 판정(길이 y: 머리 빨강 → 꼬리 파랑, 흐릴수록 깊이 범위가 넓어 불확실)', font=font(17), fill='white')
    y = 44
    for lab, r in show:
        for k, i in enumerate(ids):
            img.paste(tint(i, r), (8 + k * (T + 8), y + 22))
            d.text((8 + k * (T + 8), y), f'{lab}: {_role(views, i)} {r["turn_ids"][i]:.0f}°', font=font(14), fill='yellow')
        y += T + 40
    for t_ in lines:
        d.text((8, y), t_, font=font(13), fill=(220, 220, 220))
        y += 21
    img.save(path)


def view_kind(f):
    return 'top' if 'top' in f else 'rear' if 'azim180' in f else 'side'


def fit_coherent(vdir, odir, ids=None):
    """Every drawn view's camera but the front's fitted so the views agree with each other (silhouette coherence),
    each view in turn, coarse to fine, twice round. The pictures are framed by box (prepare_views.py) and stay.
    → the views copied to odir with the fitted cameras; camera_fit.json per view: coherence before / after, angles."""
    meta, views = load_views(vdir)
    ids = ids if ids is not None else real_ids(vdir, meta)
    H = Hull(views)
    c2w0 = {i: np.array(views[i]['frame']['transform_matrix']) for i in ids}
    cams = dict(c2w0)
    ang = {i: (0.0, 0.0, 0.0) for i in ids}
    base, base_v = H.coherence(cams, ids)
    mc = model_check(vdir, [f['file_path'] for f in meta['frames']])
    # the views' quarter turns, each view against the structure the other three make together (one_vs_three; the
    # main), the features (joint_turns) and silhouette coherence assisting (choose_1v3) — then the small turns fitted
    plan_turn, plan_draw = None, None
    turn = {i: 0.0 for i in ids}

    timing = []

    def judge(base=None, feats=None):
        t0 = time.time()
        rows, feats, draw = joint_turns(vdir, views, ids, c2w0, H, base=base, feats=feats)
        t1 = time.time()
        table, odraw = one_vs_three(vdir, views, ids, c2w0, H, base=base)
        timing.append(dict(features=round(t1 - t0, 1), one_vs_three=round(time.time() - t1, 1)))
        print(f'[cameras] timing: features {t1 - t0:.1f} s, 1:3 {time.time() - t1:.1f} s', flush=True)
        for r in rows:
            got = table[tuple(r['turn_ids'][i] for i in ids)]
            r['per_view'] = {v: got[v][0] for v in ids}
            r['parts'] = {v: got[v][1] for v in ids}
            vals = [got[v][0] for v in ids[1:] if got[v][0] is not None]
            r['score'] = round(float(np.mean(vals)), 4) if vals else None
        rows.sort(key=lambda r: -(r['score'] if r['score'] is not None else -9))
        return rows, feats, draw, odraw, table

    pre, prelevel_rec, symv = {i: 0.0 for i in ids}, None, set()
    if CAM_PRELEVEL:
        prelevel_rec = {}
        for k, i in enumerate(ids):
            f = views[i]['frame']['file_path']
            kind = 'front' if k == 0 else view_kind(f)
            line, mio = drawing_tilt(views[i]['alpha'].cpu().numpy(), {'side': 'side', 'top': 'plan'}.get(kind, 'mirror'))
            axis = AXES[2] if kind in ('front', 'rear') else AXES[1]
            r, miss = roll_for(c2w0[i], views[i]['fov'], axis, line)
            # a drawing whose own line the rig's axis cannot meet (more than PL_MISS degrees off) gives no tilt: the line
            # is not that axis (10-15 owl: the side's long line is its height, 92.8° — the length-axis assumption of a
            # vehicle's side — 72° from any roll; it was turned the full 15° limit). Biplane side: 0.02° off, kept
            if miss > float(os.environ.get('PL_MISS', '5')):
                r = 0.0
            pre[i] = r
            if mio is not None and mio >= PL_SYM:
                symv.add(i)
            prelevel_rec[f] = dict(kind=kind, line_deg=round(line, 2), mirror_iou=round(mio, 3) if mio is not None else None,
                                   roll=round(r, 2), symmetric=i in symv, fit_miss_deg=round(miss, 2))
        print(f'[cameras] prelevel (each drawing against the 3D axes, before 1:3): {prelevel_rec}', flush=True)
    # 1:3 abstains where it cannot stand (10-18): a view is judged by the structure the OTHER views make together — with
    # one other view there is no "1 against the rest", only one picture against one; the rig's quarter turns stay
    abstained = None
    if len(ids) == 2:
        abstained = 'two drawn views: no 1:3 (one view against one) — the rig\'s quarter turns kept'
        print(f'[cameras] 1:3 abstains: {abstained}', flush=True)
        for i in (ids if CAM_PRELEVEL else []):              # each drawing's own tilt still applies
            ang[i] = (0.0, 0.0, pre[i])
            cams[i] = camera(c2w0[i], *ang[i])
    if len(ids) > 2:
        rows, feats, plan_draw, one_draw, table = judge(base={i: (0.0, 0.0, pre[i]) for i in ids} if CAM_PRELEVEL else None)
        chosen, info = choose_1v3(rows, ids, table)
        turn.update(chosen['turn_ids'])
        # the rig is the base, the 1:3 judgment its correction (user 10-15: both used, one assisting): a view leaves the
        # rig's quarter turn only where its own 1:3 margin shows the evidence (≥ PLAN_MARGIN); the drawn tilt (prelevel)
        # is applied always. Owl sheet (front / side / rear): side 0.0068, rear 0.0047 — the other views are front and
        # rear on one axis, no depth for the side to be judged by — both stay at the rig; biplane: 0.104 / 0.068 / top
        # 0.054, its top's 180° kept. And none at all when the judgment is unsure (its margins below PLAN_MARGIN, the
        # features deciding): each view's margin is measured with the others at their judged turns, so one view's margin
        # over a wrong neighbour vouches for nothing (10-15 owl, framed at 0.75: rear 0.023 with the side at 270°; the
        # rig-or-fit choice let the turns through at 0.904 against the rig's 0.896 — a monster). CAM_TURN_GATE=0: the
        # judged turns as they are
        if os.environ.get('CAM_TURN_GATE', '1') == '1':
            held = {}
            for v in ids[1:]:
                m_v = chosen['margins'].get(v)
                a_v = (chosen.get('axis_margins') or {}).get(v)
                # a quarter turn whose axis is clear stays even when its half-turn is not (10-26: the ship's plan was
                # held at the rig — its length laid across — though every judged combination put it at 90° or 270°)
                if turn[v] in (90.0, 270.0) and a_v is not None and a_v >= info['tie']:
                    continue
                if turn[v] != 0.0 and (info['unsure'] or m_v is None or m_v < info['tie']):
                    held[_role(views, v)] = turn[v]
                    turn[v] = 0.0
            if held:
                print(f'[cameras] quarter turns without evidence held at the rig: {held} (margins below {info["tie"]})', flush=True)
            info['held_at_rig'] = held
        # CAM_FIXED (10-27): views whose turn the person chose in the web page (the picture already turned) — kept at
        # the rig whatever the judgment says
        fixed = [x for x in os.environ.get('CAM_FIXED', '').split(',') if x]
        for v in ids[1:]:
            if views[v]['frame']['file_path'] in fixed:
                info.setdefault('fixed_by_person', {})[_role(views, v)] = turn[v]
                turn[v] = 0.0
        if info.get('fixed_by_person'):
            print(f'[cameras] turns chosen by the person, kept at the rig (judged: {info["fixed_by_person"]})', flush=True)
        keep = lambda r: {k: ({_role(views, v): x for v, x in val.items()} if k in ('per_view', 'parts', 'margins', 'axis_margins') else val)
                          for k, val in r.items() if k != 'turn_ids'}
        plan_turn = dict(chosen={**chosen['turns'], **{_role(views, v): turn[v] for v in ids}}, judged=chosen['turns'], **{k: v for k, v in keep(chosen).items() if k != 'turns'}, **info,
                         best=[keep(r) for r in rows[:10]])
        print(f'[cameras] view turns (1:3): {chosen["turns"]} — mean {chosen["score"]}, per view '
              f'{ {_role(views, v): x for v, x in chosen["per_view"].items()} }, margins '
              f'{ {_role(views, v): x for v, x in chosen["margins"].items()} }' + (' (unsure: features decided)' if info['unsure'] else ''), flush=True)
        for r in rows[:5]:
            print(f'[cameras]   {r["turns"]}: mean {r["score"]}, stands {r["stands"]}, features {r["joint"]}, coherence {r["coherence"]}', flush=True)
        for i in (ids if CAM_PRELEVEL else ids[1:]):
            ang[i] = (0.0, 0.0, turn[i] + pre[i])
            cams[i] = camera(c2w0[i], *ang[i])
    # CAM_FIT=0 (structure first, user 10-14): no small-angle silhouette fit — the drawings' disagreements are not
    # absorbed into camera turns (they tilted the side 12° past its own drawn axis and split the generated body); each
    # view keeps its own drawn tilt (prelevel) and its 1:3 quarter turn, the structure stage (struct_stage.py) reads
    # what the views share and where they differ
    band = {}
    for rnd in range((3 if CAM_PRELEVEL else 2) if os.environ.get('CAM_FIT', '1') == '1' else 0):
        for i in (ids if CAM_PRELEVEL else ids[1:]):
            kind = 'front' if i == ids[0] else view_kind(views[i]['frame']['file_path'])
            (by, bp, br), lam = CAM_LIMITS[kind]
            q = turn[i] + pre[i]
            n_c = constraining(c2w0, i, ids)
            band[views[i]['frame']['file_path']] = dict(constraining=n_c, reference=CAM_NREF[kind],
                                                        cost=None if n_c < 2 else round(lam * CAM_NREF[kind] / n_c, 5))
            if n_c < 2:
                continue                             # not fitted: the rig, the drawn tilt and the 1:3 quarter turn stay
            lam = lam * CAM_NREF[kind] / n_c
            if i in symv:
                by, br = 0.0, 0.0                    # a symmetric drawing: yaw 0, its roll from the mirror axis; pitch left
            starts = [ang[i]]
            m_ = (mc or {}).get(views[i]['frame']['file_path'])
            nominal = {'view01_azim090.png': -90.0, 'view02_azim180.png': 180.0, 'view03_azim270.png': 90.0}.get(views[i]['frame']['file_path'])
            if m_ and nominal is not None and rnd == 0:
                dy = (m_['yaw'] - nominal + 180) % 360 - 180
                starts += [(float(np.clip(dy, -40, 40)), float(np.clip(-m_['pitch'], -40, 40)), q),
                           (float(np.clip(-dy, -40, 40)), float(np.clip(m_['pitch'], -40, 40)), q)]

            def clip(a_):
                # within the view kind's bounds; the roll about the view's quarter turn
                return (float(np.clip(a_[0], -by, by)), float(np.clip(a_[1], -bp, bp)), q + float(np.clip(a_[2] - q, -br, br)))

            def sc(a_):
                # many cameras keep two outlines coherent: a cost per degree of turning away from the drawn layout
                # (CAM_LIMITS, scaled by the evidence above) — of the cameras that explain the views about as well, the
                # smallest turn
                cc = dict(cams)
                cc[i] = camera(c2w0[i], *a_)
                return H.coherence(cc, ids)[0] - lam * (abs(a_[0]) + abs(a_[1]) + abs(a_[2] - q))
            starts = list(dict.fromkeys(clip(a_) for a_ in starts))
            best = max(((sc(a_), a_) for a_ in starts), key=lambda t: t[0])
            for step, span in ((8.0, 40.0), (3.0, 9.0), (1.0, 3.0), (0.5, 1.0)):
                y0, p0, r0 = best[1]
                for dy_ in np.arange(-span, span + 1e-6, step):
                    for dp in np.arange(-span, span + 1e-6, step):
                        for dr_ in np.arange(-min(span, 12), min(span, 12) + 1e-6, step):
                            a_ = clip((y0 + dy_, p0 + dp, r0 + dr_))
                            v_ = sc(a_)
                            if v_ > best[0]:
                                best = (v_, a_)
            ang[i] = best[1]
            cams[i] = camera(c2w0[i], *ang[i])
    # CAM_PITCH=1 (10-25, docs/PLAN_1025.md): each end view's pitch — a drawn front / rear seen from above — from the
    # extents (view_pitch.py: the side's outline through the end camera against the drawing's height / width with the
    # plan's width); where the evidence does not hold the view keeps the rig. The framing it needs (scale, shift) is put
    # on the copied pictures below. On by default (user 10-26); CAM_PITCH=0 turns it off
    pitch_rec = None
    if os.environ.get('CAM_PITCH', '1') == '1':
        from image_to_3d.camera import view_pitch
        cur = {views[i]['frame']['file_path']: (cams[i], views[i]['fov']) for i in ids}
        pitch_rec = view_pitch.estimate(vdir, cur)
        for i in ids:
            r_ = pitch_rec.get(views[i]['frame']['file_path'])
            if isinstance(r_, dict) and not r_.get('abstained') and r_.get('pitch'):
                ang[i] = (ang[i][0], ang[i][1] + r_['pitch'], ang[i][2])
                cams[i] = camera(c2w0[i], *ang[i])
        pitch_rec['fill_scale'] = float(os.environ.get('FILL_SCALE', 1))
    fin, fin_v = H.coherence(cams, ids)
    if os.path.abspath(odir) != os.path.abspath(vdir):
        if os.path.isdir(odir):
            shutil.rmtree(odir)
        shutil.copytree(vdir, odir)
    if pitch_rec is not None:
        from image_to_3d.camera import view_pitch
        view_pitch.apply(odir, {f: r_ for f, r_ in pitch_rec.items() if isinstance(r_, dict)})
        json.dump(pitch_rec, open(os.path.join(odir, 'pitch_fit.json'), 'w'), indent=1)
    recs = {}
    for k, i in enumerate(ids):
        f = views[i]['frame']['file_path']
        meta['frames'][i]['transform_matrix'] = cams[i].tolist()
        y, p, r = ang[i]
        rec = dict(coherence_rig=round(base_v[k], 4), coherence_fit=round(fin_v[k], 4), yaw=float(y), pitch=float(p), roll=float(r))
        m_ = (mc or {}).get(f)
        if m_:
            rec['model_consistency'] = m_['consistency']
        # a view that, at its best camera, still carves the others away is drawn of another object (or so far off
        # any camera that it cannot be placed): reported, and left out unless the 3D vision model vouches for it
        # (CAM_FIT=0, structure first: no view is left out on one number — where it disagrees the structure stage turns
        # it down in that place only)
        rec['agrees'] = bool(k == 0 or os.environ.get('CAM_FIT', '1') == '0' or fin_v[k] >= float(os.environ.get('MIN_COHERENCE', 0.5))
                             or (m_ is not None and m_['consistency'] is not None and m_['consistency'] >= 0.6))
        recs[f] = rec
        print(f'[cameras] {f}: coherence {base_v[k]:.3f} (rig) → {fin_v[k]:.3f} at yaw {y:+.1f}°, pitch {p:+.1f}°, roll {r:+.1f}°'
              + ('' if rec['agrees'] else ' — disagrees'), flush=True)
    json.dump(meta, open(os.path.join(odir, 'transforms.json'), 'w'), indent=1)
    vj = json.load(open(os.path.join(odir, 'views.json')))
    drop = [f for f, r in recs.items() if not r['agrees']]
    if drop:
        vj['real'] = [f for f in vj['real'] if f not in drop]
        vj['dropped'] = {f: f'coherence {recs[f]["coherence_fit"]:.3f} at its best camera' for f in drop}
        json.dump(vj, open(os.path.join(odir, 'views.json'), 'w'), indent=1)
        print(f'[cameras] left out: {vj["dropped"]}', flush=True)
    if plan_turn is not None:
        # the check: the combinations judged again at the fitted cameras (the small turns kept, the quarter turns
        # varied) — recorded, not acted on
        # (CAM_FIT=0, no small turns fitted: the cameras are the judged ones — judging them again only repeats it,
        # 50–70 s; 10-18 optimisation)
        if os.environ.get('CAM_FIT', '1') == '0':
            info['after_fit'] = '맞춤 없음(CAM_FIT=0) — 판정한 카메라 그대로'
            plan_turn['after_fit'] = dict(same=True, skipped='no small-turn fit')
        else:
            rows2, _, _, _, table2 = judge(base={i: (ang[i][0], ang[i][1], ang[i][2] - turn[i]) for i in ids}, feats=feats)
            first2, _ = choose_1v3(rows2, ids, table2)
            same = first2['turn_ids'] == chosen['turn_ids']
            info['after_fit'] = (f'선택 {"같음" if same else "다름: " + str(first2["turns"])} (1:3 평균 {first2["score"]}, 시점별 여유 '
                                 f'{ {_role(views, v): m for v, m in first2["margins"].items()} })')
            plan_turn['after_fit'] = dict(same=bool(same), best=[keep(r) for r in rows2[:5]])
        plan_turn['timing'] = timing
        plan_turn['grid'] = dict(PLAN_PX=int(os.environ.get('PLAN_PX', '144')), PLAN_GRID=int(os.environ.get('PLAN_GRID', '24')))
        print(f'[cameras] check at the fitted cameras: {info["after_fit"]}', flush=True)
        picture_1v3(os.path.join(odir, 'plan_turn_1v3.png'), vdir, views, ids, rows, chosen, info, one_draw)
        plan_turn_picture(os.path.join(odir, 'plan_turn.png'), vdir, views, ids, rows, chosen, info, feats, plan_draw)
    json.dump(dict(views=recs, coherence_rig=round(base, 4), coherence_fit=round(fin, 4), plan_turn=plan_turn, prelevel=prelevel_rec,
                   plan_abstained=abstained, fit_evidence=band or None, pitch=pitch_rec),
              open(os.path.join(odir, 'camera_fit.json'), 'w'), indent=1)
    print(f'[cameras] silhouette coherence {base:.3f} (rig) → {fin:.3f} (fitted)', flush=True)
    return recs


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'check':
        check(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    elif mode == 'coherent':
        fit_coherent(sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else None)
    elif mode == 'fit':
        fit(sys.argv[2], sys.argv[3], sys.argv[4], [int(x) for x in sys.argv[5].split(',')] if len(sys.argv) > 5 else None)
    elif mode == 'symmetry':
        # symmetry <views dir> <out.json>: stage 6's symmetry evidence from the drawings alone (the views that show the
        # width — front, rear, plan — each measures its own mirror; a word stands when the others agree; strength 0
        # with fewer than two such views) — make_asset.py's post-process mirror asks it when stage 6 did not run
        vj_s = json.load(open(os.path.join(sys.argv[2], 'views.json')))
        width_views = {'view00_azim000.png': 'mirror', 'view02_azim180.png': 'mirror', 'view04_top.png': 'plan'}
        sym = {}
        for f in vj_s['real']:
            if f in width_views:
                a_s = np.asarray(Image.open(os.path.join(sys.argv[2], f)).convert('RGBA'))[..., 3] > 127
                _, iou = drawing_tilt(a_s, width_views[f])
                sym[f] = dict(mirror_iou=round(float(iou), 3), says=bool(iou >= float(os.environ.get('ST_SYM', '0.8'))))
        for f in sym:
            others = [sym[g]['says'] for g in sym if g != f]
            sym[f]['others_agree'] = (sum(o == sym[f]['says'] for o in others) >= len(others) / 2) if others else None
        e = (sum(1 for v in sym.values() if v['says'] and v['others_agree']) / len(sym)) if len(sym) >= 2 else 0.0
        json.dump(dict(views=sym, strength=round(e, 3)), open(sys.argv[3], 'w'), indent=1)
        print(f'[cameras] symmetry evidence {sym} → strength {e:.2f}', flush=True)
    elif mode == 'hull':
        # hull <views dir> <out.json>: the share of the unit cube inside the drawn views' visual hull at their cameras
        # (make_asset.py sizes the object in frame by it before generating)
        meta_h, views_h = load_views(sys.argv[2])
        ids_h = real_ids(sys.argv[2], meta_h)
        occ = Hull(views_h).occupancy({i: np.array(views_h[i]['frame']['transform_matrix']) for i in ids_h}, ids_h)
        json.dump({'fraction': float(occ.mean()), 'views': len(ids_h)}, open(sys.argv[3], 'w'))
    else:
        raise SystemExit(__doc__)
