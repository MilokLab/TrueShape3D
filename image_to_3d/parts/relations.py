"""
Stage 3 — relations: from stage 2's parts, what the drawn views say about how the shape's pieces stand, then the parts
re-organised on that (last, so stage 4 — part-weighted generation and assembly — takes them). Order (user, 10-06):

  1 witnesses  each drawn view's depth from five commercial-use models, each in the role it was planned for:
               relation witnesses (3D positions, contacts): VGGT-1B-Commercial (one view at a time — run jointly it read
               nothing of the biplane's side and top views), MapAnything (apache) and Depth Anything 3 BASE, the last two
               GIVEN our fitted cameras; in-view order witnesses: MoGe-2 (told our field of view) and Depth Anything 3
               MONO-LARGE. Every model's DEPTH only: per view fitted to our shape's depth by a scale and a shift (RANSAC),
               the points put on OUR rays — a model's own reading of the camera (photograph-like, 40–48°) never enters.
               A witness-view fitting badly (median > 10 % of the size) does not vote. (geo_witness.py, geo_cameras.py)
     reliability  each witness, per view and pixel, judged against the DRAWING (never against the other witnesses —
               a model that alone reads the wheels right keeps its say there — nor our shape): its point projected into
               every other drawn view lands on that view's object, its depth turns where the drawing has an outline,
               its own confidence
  2 evidence   for every pair of touching candidates (stage 2's over-segmentation):
               - each witness: across their border in each view (only where our own surface runs on there — a real
                 contact, not an occlusion edge), does the drawing's surface run on (no depth jump, normals continue) or
                 jump? Then every witness at once, weighed by its reliability there: witnesses reliable there that
                 contradict each other leave it unclear; one reliable witness carries it alone
               - our shape: the mesh normals each side of the border — a concave crease or a smooth run
               - SAM 3 (stage 2's instances): which candidates an instance holds together, which it sets apart
  3 re-organise  stage 2's parts corrected on all that — nothing thrown away:
               - split: borders the vote calls a jump, our shape a concave crease the vote does not contradict, or SAM 3 a
                 cut (an instance holding one side of a part, hardly the other, in two views or more)
               - merge: touching parts whose border runs on (the vote; our shape's smooth run where no witness saw it)
                 and is no crease, unless SAM 3 sets them apart more than it holds them together
               - geometry no part holds (mesh away from the structure cells) becomes parts of its own
               - labels (user, 10-12): an index and common attributes, not a noun — P00… by size, shape (rod / plate /
                 block), place in the object's own frame (height, length, side L / C / R — the mirror plane found on the
                 shape), mirror pair; the SAM 3 words (best match first) kept as evidence only (part_index)
  4 relations  on the final parts — is each part in its place? (stage 4's input) Its centre against the relation
               witnesses', which part is in front where two overlap (ours vs each witness, voted; their disagreements),
               whether touching parts touch in the drawing too; each view's visibility of each part and what hides it;
               and the drawing's own pieces (SAM 3 instances) laid on our parts: two pieces the drawing keeps apart inside
               one of ours in two views or more = grown together (a tail fin into the body), a piece our shape hardly
               covers = lost, one spread over several of ours = split
(Thin lines are the post-process's lines.py; the drawing-vs-shape differences differences.py.)

Pictures r1…r5, relations.json, parts3.npz. (runtime/envs/main/bin/python)
usage: relations.py <stage-2 dir (raw.pt, parts.npz)> <views_fit dir> <witness dir> <sam3 cache.npz> <out dir>
  witness dir: single/<view>_geo.npz (VGGT, geo_cameras.py one view each) and w_<model>/<view>.npz (geo_witness.py)
"""
import json
import os
import sys
import time

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw
from image_to_3d.paths import label_font
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
from image_to_3d.parts import part_split as PS  # noqa: E402

R = PS.R
T = 300
BG = (40, 40, 44)
JUMP = float(os.environ.get('REL_JUMP', '0.03'))          # 3D gap across a border = a jump (≈ one 32³ cell)
WQ_MAX = float(os.environ.get('REL_WQ', '0.10'))          # a witness-view fitting worse than this does not vote
REL_HI = float(os.environ.get('REL_HI', '0.5'))           # a witness this reliable at a spot is a 'reliable' one there
REL_SIG = float(os.environ.get('REL_SIG', '4'))           # px (at 512): the window the outline agreement is read over
VGGT_CONF = 1.5
WITNESSES = [('vggt', 'relation'), ('mapanything', 'relation'), ('da3', 'relation'), ('moge2', 'order'), ('da3mono', 'order')]
NAMES = {'vggt': 'VGGT', 'mapanything': 'MapAnything', 'da3': 'DA3 BASE', 'moge2': 'MoGe-2', 'da3mono': 'DA3 MONO'}


def font(n=16):
    return label_font(n)


class Raster:
    """Our mesh under a view's fitted camera at R²: triangle id, our 3D point and depth per pixel."""

    def __init__(self, V, F):
        from image_to_3d import raster as dr
        self.dr = dr
        self.ctx = dr.RasterizeCudaContext()
        self.P = torch.tensor(V, dtype=torch.float32, device='cuda')
        self.W = torch.stack([self.P[:, 0], -self.P[:, 2], self.P[:, 1]], 1)
        self.F = torch.tensor(F, dtype=torch.int32, device='cuda')

    def view(self, c2w, fov):
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device='cuda')
        c = self.W @ w2c[:3, :3].T + w2c[:3, 3]
        f = 1.0 / np.tan(fov / 2)
        w = -c[:, 2]
        clip = torch.stack([f * c[:, 0], f * c[:, 1], (w - 2.0) / 3.0 * w, w], 1)[None].contiguous()
        rast, _ = self.dr.rasterize(self.ctx, clip, self.F, (R, R))
        pos, _ = self.dr.interpolate(self.P[None].contiguous(), rast, self.F)
        dep, _ = self.dr.interpolate(w[None, :, None].contiguous(), rast, self.F)
        tri = (rast[0, ..., 3].long() - 1).flip(0).cpu().numpy()
        return tri, pos[0].flip(0).cpu().numpy(), dep[0, ..., 0].flip(0).cpu().numpy()


def _view_faces(self, c2w, fov, faces):
    """Only the given faces drawn: what a view would see of one part with nothing in front of it."""
    w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device='cuda')
    c = self.W @ w2c[:3, :3].T + w2c[:3, 3]
    f = 1.0 / np.tan(fov / 2)
    w = -c[:, 2]
    clip = torch.stack([f * c[:, 0], f * c[:, 1], (w - 2.0) / 3.0 * w, w], 1)[None].contiguous()
    Fs = self.F[torch.tensor(faces, device='cuda')].contiguous()
    rast, _ = self.dr.rasterize(self.ctx, clip, Fs, (R, R))
    tri = (rast[0, ..., 3].long() - 1).flip(0).cpu().numpy()
    return tri, None, None


Raster.view_faces = _view_faces


def smooth_normals(P, ok):
    """Normals of a pixel-aligned point map (5×5 mean first), NaN where not ok."""
    Q = np.where(ok[..., None], P, 0.0)
    k = np.ones((5, 5)) / 25
    wn = ndimage.convolve(ok.astype(float), k, mode='nearest')
    Qs = np.stack([ndimage.convolve(Q[..., i], k, mode='nearest') for i in range(3)], -1) / np.maximum(wn[..., None], 1e-6)
    dx = np.zeros_like(Qs)
    dy = np.zeros_like(Qs)
    dx[:, 1:-1] = Qs[:, 2:] - Qs[:, :-2]
    dy[1:-1] = Qs[2:] - Qs[:-2]
    n = np.cross(dx, dy)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    n[~ok] = np.nan
    return n


def symmetry_frame(V):
    """The object's own frame (user, 10-12): the generated shape stands turned in the generator's frame (a biplane
    ~15° about the vertical), so its left/right and front/rear are read in a frame set by its mirror symmetry. Up is
    the generator's +y; the mirror plane holds it and is turned about it by θ — the θ whose mirror image of the shape
    lies nearest the shape itself (median distance, plane through the centroid), −45…45° by 1° then ±1° by 0.1°.
    Forward points to the front camera's side (+z), right = forward × up (the object's own right, facing forward).
    → dict(theta, centre, right, up, forward, mirror_error)"""
    P = V[:: max(1, len(V) // 20000)].astype(np.float64)
    tree = cKDTree(P)
    p0 = P.mean(0)

    def err(th):
        n = np.array([np.cos(np.radians(th)), 0.0, np.sin(np.radians(th))])
        q = P - 2 * ((P - p0) @ n)[:, None] * n
        return float(np.median(tree.query(q)[0]))

    th = min(np.arange(-45, 45.01, 1.0), key=err)
    th = min(np.arange(th - 1, th + 1.001, 0.1), key=err)
    n = np.array([np.cos(np.radians(th)), 0.0, np.sin(np.radians(th))])
    up = np.array([0.0, 1.0, 0.0])
    fwd = np.cross(n, up)
    fwd = fwd if fwd[2] >= 0 else -fwd
    right = np.cross(fwd, up)
    return dict(theta=round(float(th), 2), centre=p0.round(4).tolist(), right=right.round(4).tolist(), up=up.tolist(),
                forward=fwd.round(4).tolist(), mirror_error=round(err(th), 5))


def body_line(V, vpart, labels, fr):
    """The body's centre line in the object's own frame (stage 3 measures it, stage 6 uses it — user 10-14: measuring
    belongs to the relations, symmetrising to stage 6): the largest centre block part, its core (within 0.06 of its
    median width) fitted by a line w(l) = a + b·l. None when there is no centre block."""
    p0, r, u, f = (np.array(fr[k]) for k in ('centre', 'right', 'up', 'forward'))
    X = np.stack([(V - p0) @ r, (V - p0) @ u, (V - p0) @ f], 1)
    cblk = [x for x in labels if x.get('side') == 'C' and x.get('shape') == 'block']
    if not cblk:
        return None
    bp = max(cblk, key=lambda x: x['vertices'])['part']
    mb = vpart == bp
    core = mb & (np.abs(X[:, 0] - np.median(X[mb, 0])) < 0.06)
    if core.sum() < 10:
        return None
    coef = np.linalg.lstsq(np.stack([np.ones(core.sum()), X[core, 2]], 1), X[core, 0], rcond=None)[0]
    return dict(part=int(bp), a=round(float(coef[0]), 5), b=round(float(coef[1]), 5))


def part_index(V, vpart, labels, fr=None):
    """Parts as index + common attributes (user, 10-12), not SAM 3 nouns: P00, P01, … by size (vertices, largest
    first; ties by height then length), each with its shape (rod / plate / block), where its centre sits in the
    object's own frame (symmetry_frame) — length front / mid / rear, height upper / mid / lower by thirds of the
    object's extent; side C when it lies across the mirror plane or its centre within 5 % of the half-width of it,
    else L / R (the object's own left and right) — its share of the vertices, and its mirror pair (the opposite-side
    part of the same shape whose mirrored centre lies nearest, within 8 % of the object's size). Name: P03_plate_upper_mid_C.
    The SAM 3 words stay as evidence (words, the old name and how it was found). → order, labels, frame"""
    fr = fr or symmetry_frame(V)
    p0, r, u, f = (np.array(fr[k]) for k in ('centre', 'right', 'up', 'forward'))
    X = np.stack([(V - p0) @ r, (V - p0) @ u, (V - p0) @ f], 1)          # right, up, forward
    lo, hi = X.min(0), X.max(0)
    size = float(np.linalg.norm(hi - lo))
    half = max(abs(lo[0]), abs(hi[0]))
    info = []
    for lab in labels:
        sel = vpart == lab['part']
        Y = X[sel]
        c = Y.mean(0) if len(Y) else np.zeros(3)
        t = (c - lo) / np.maximum(hi - lo, 1e-9)
        third = lambda x, names: names[min(2, int(x * 3))]
        across = len(Y) and Y[:, 0].min() < -0.05 * half and Y[:, 0].max() > 0.05 * half and abs(c[0]) < 0.25 * half
        side = 'C' if across or abs(c[0]) < 0.05 * half else ('R' if c[0] > 0 else 'L')
        info.append(dict(lab, shape=shape_word(V[sel][:: max(1, sel.sum() // 3000)]) if sel.sum() else 'piece',
                         height=third(t[1], ('lower', 'mid', 'upper')), length=third(t[2], ('rear', 'mid', 'front')),
                         side=side, share=round(float(sel.mean()), 4), centre=c.round(4).tolist()))
    order = sorted(range(len(info)), key=lambda i: (-info[i]['vertices'], -info[i]['centre'][1], -info[i]['centre'][2]))
    out = []
    for k, i in enumerate(order):
        d = info[i]
        out.append(dict(part=k, id=f'P{k:02d}', name=f'P{k:02d}_{d["shape"]}_{d["height"]}_{d["length"]}_{d["side"]}',
                        shape=d['shape'], height=d['height'], length=d['length'], side=d['side'], share=d['share'],
                        centre=d['centre'], pair=None, words=d['words'], old_name=d['name'], how=d['how'], iou=d['iou'],
                        vertices=d['vertices']))
    best = {}
    for a in out:
        if a['side'] not in ('L', 'R'):
            continue
        m = np.array(a['centre']) * np.array([-1, 1, 1])
        cand = [(np.linalg.norm(np.array(b['centre']) - m), b['id']) for b in out
                if b['side'] not in ('C', a['side']) and b['shape'] == a['shape']]
        if cand and min(cand)[0] < 0.08 * size:
            best[a['id']] = min(cand)[1]
    for a in out:                                              # a pair only when each is the other's nearest
        q = best.get(a['id'])
        a['pair'] = q if q and best.get(q) == a['id'] else None
    return order, out, fr


def shape_word(pts):
    """rod / plate / block from the spread of a part's points: flat (thinnest ≪ middle) = plate, whatever its length —
    a wing of aspect 5 is a plate, not a rod (10-12: the old rule, both minor spreads < 25 % of the longest = rod,
    called the biplane's upper wing a rod); long with a roundish cross-section = rod; the rest block."""
    if len(pts) < 4:
        return 'piece'
    ev = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((pts - pts.mean(0)).T)), 0))[::-1]
    a, b, c = ev + 1e-9
    if c / b < 0.3:
        return 'plate'
    if b / a < 0.25:
        return 'rod'
    return 'block'


def load_witness(wdir, name, fname):
    """(depth, conf) of one view at the witness' own resolution, or None."""
    if name == 'vggt':
        p = os.path.join(wdir, 'single', fname[:-4] + '_geo.npz')
        if not os.path.exists(p):
            return None
        z = np.load(p)
        return z['pts'][0][..., 2], np.where(z['mask'][0], z['conf'][0], 0.0)
    p = os.path.join(wdir, f'w_{name}', fname[:-4] + '.npz')
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return z['depth'], z['conf']


def fit_depth(Dw, dep, ok, extent, rng):
    """Our depth ≈ s · witness depth + t on the pixels both have (RANSAC on two points, least squares on the inliers)."""
    ys, xs = np.nonzero(ok)
    j = rng.choice(len(ys), min(8000, len(ys)), replace=False)
    x_, y_ = Dw[ys[j], xs[j]], dep[ys[j], xs[j]]
    best, inl = -1, None
    for _ in range(500):
        a_, b_ = rng.choice(len(x_), 2, replace=False)
        if abs(x_[a_] - x_[b_]) < 1e-9:
            continue
        sc = (y_[a_] - y_[b_]) / (x_[a_] - x_[b_])
        if sc <= 0:
            continue
        sh = y_[a_] - sc * x_[a_]
        m = np.abs(sc * x_ + sh - y_) < 0.02 * extent
        if m.sum() > best:
            best, inl = int(m.sum()), m
    if inl is None or inl.sum() < 10:
        return None
    (sc, sh), *_ = np.linalg.lstsq(np.stack([x_[inl], np.ones(inl.sum())], 1), y_[inl], rcond=None)
    return float(sc), float(sh), float(inl.mean())


def view_entries(V, F, vlist, fov, sam, tcand=None):
    """Per drawn view: our mesh rasterised under its fitted camera (triangle, point, depth), the drawing's object and
    its kept SAM 3 instances."""
    ras = Raster(V, F)
    vw = []
    for fname, c2w in vlist:
        tri, pos, dep = ras.view(c2w, fov)
        obj = np.unpackbits(sam[fname]['obj'])[:R * R].reshape(R, R).astype(bool)
        insts = []
        for w_, sc, pk in sam[fname]['insts']:
            m = np.unpackbits(pk)[:R * R].reshape(R, R).astype(bool)
            if PS.judge(m, obj) == 'keep':
                insts.append(dict(word=w_, score=sc, mask=m))
        cm = np.where(tri >= 0, tcand[np.maximum(tri, 0)], -1) if tcand is not None else None
        vw.append(dict(file=fname, c2w=c2w, tri=tri, pos=pos, dep=dep, obj=obj, insts=insts, cmap=cm, wit={}))

    return vw, ras


def fit_witnesses(vw, wdir, views_dir, fov, extent):
    """Stage 3's step 1 (witnesses, depth only, fitted per view, points on our rays) and 1b (each witness's
    reliability per view and pixel, judged against the drawing): fills e['wit'] of every view entry.
    → (wq: per witness and view the fit, relq: per witness and view the mean reliability)"""
    f_ = 1.0 / np.tan(fov / 2)
    uu = ((np.arange(R) + 0.5) / R) * 2 - 1
    gx, gy = np.meshgrid(uu, -uu)
    # 1 witnesses: depth only, fitted per view, points on our rays
    rng = np.random.default_rng(0)
    wq = {}
    for wname, role in WITNESSES:
        wq[wname] = []
        for e in vw:
            got = load_witness(wdir, wname, e['file'])
            if got is None:
                wq[wname].append(dict(file=e['file'], used=False, why='missing'))
                continue
            Dw, Cw = got
            gi = np.minimum(((np.arange(R) + 0.5) * Dw.shape[0] / R).astype(int), Dw.shape[0] - 1)
            Dw, Cw = Dw[gi][:, gi], Cw[gi][:, gi]
            okw = e['obj'] & np.isfinite(Dw) & (Dw > 0) & (Cw >= (VGGT_CONF if wname == 'vggt' else 1e-6))
            fitpx = okw & (e['tri'] >= 0)
            if fitpx.sum() < 60:
                wq[wname].append(dict(file=e['file'], used=False, why=f'{int(fitpx.sum())} pixels'))
                continue
            ft = fit_depth(Dw, e['dep'], fitpx, extent, rng)
            if ft is None:
                wq[wname].append(dict(file=e['file'], used=False, why='no fit'))
                continue
            sc, sh, inl = ft
            d = sc * Dw + sh
            err = float(np.median(np.abs(d - e['dep'])[fitpx])) / extent
            use = err <= WQ_MAX
            wq[wname].append(dict(file=e['file'], used=bool(use), median_err=round(err, 4), inliers=round(inl, 3),
                                  **({} if use else dict(why=f'fit {err:.3f} > {WQ_MAX}'))))
            if not use:
                continue
            cc = np.stack([gx * d / f_, gy * d / f_, -d], -1)
            Wd = cc @ e['c2w'][:3, :3].T + e['c2w'][:3, 3]
            P = np.stack([Wd[..., 0], Wd[..., 2], -Wd[..., 1]], -1)
            e['wit'][wname] = dict(role=role, d=d, P=P, ok=okw, nrm=smooth_normals(P, okw), conf=Cw,
                                   err=np.where(fitpx, np.abs(d - e['dep']) / extent, np.nan))
    # 1b each witness's reliability, per view and per pixel, judged against the DRAWING — never against the other witnesses
    # (a model that alone reads the wheels or the nozzles right must keep its say there, user 10-06) nor our shape:
    #   consistency  its point (our ray, its depth) projected into every OTHER drawn view lands on that view's object —
    #                a depth read wrong falls on the background of a view that sees it from the side
    #   outline      where the drawing has an outline (intensity edges, SAM 3 instance borders) its depth turns there too
    #                (no outline near: neutral) — covers what the silhouettes cannot (inside a body)
    #   own          its own confidence, as a rank within the object (models' scales differ)
    #   rel = consistency × (½ + ½ outline) × (½ + ½ own), averaged over a small window
    for e in vw:
        img = np.asarray(Image.open(os.path.join(views_dir, e['file'])).convert('L').resize((R, R))).astype(float)
        gm = np.hypot(ndimage.sobel(img, 0), ndimage.sobel(img, 1))
        edges = e['obj'] & (gm >= (np.percentile(gm[e['obj']], 85) if e['obj'].any() else np.inf))
        for ins in e['insts']:
            edges |= ins['mask'] & ~ndimage.binary_erosion(ins['mask'])
        e['edges'] = ndimage.binary_dilation(edges)
        e['obj_d2'] = ndimage.binary_dilation(e['obj'], iterations=2)
    relq = {}
    for e in vw:
        for wname, w in e['wit'].items():
            ok = w['ok']
            ys, xs = np.nonzero(ok)
            pts = w['P'][ys, xs]
            hit = np.zeros(len(pts))
            cnt_ = np.zeros(len(pts))
            for e2 in vw:
                if e2 is e:
                    continue
                uv = PS.project(pts, e2['c2w'], fov).astype(int)
                inb = (uv[:, 0] >= 0) & (uv[:, 0] < R) & (uv[:, 1] >= 0) & (uv[:, 1] < R)
                hit[inb] += e2['obj_d2'][uv[inb, 1], uv[inb, 0]]
                cnt_[inb] += 1
            cons = np.zeros((R, R))
            cons[ys, xs] = np.where(cnt_ > 0, hit / np.maximum(cnt_, 1), 0.5)
            dfill = np.where(ok, w['d'], np.nanmedian(w['d'][ok]))
            dg = np.hypot(ndimage.sobel(dfill, 0), ndimage.sobel(dfill, 1))
            dedge = ndimage.binary_dilation(ok & (dg >= np.percentile(dg[ok], 85)), iterations=2)
            num = ndimage.gaussian_filter((e['edges'] & dedge).astype(float), REL_SIG)
            den = ndimage.gaussian_filter(e['edges'].astype(float), REL_SIG)
            outline = np.where(den > 0.02, np.clip(num / np.maximum(den, 1e-6), 0, 1), 1.0)
            cv = w['conf'][ys, xs]
            own = np.ones((R, R))
            if np.ptp(cv) > 1e-6:
                rk = np.argsort(np.argsort(cv))
                own[ys, xs] = rk / max(len(rk) - 1, 1)
            rel = cons * (0.5 + 0.5 * outline) * (0.5 + 0.5 * own)
            num = ndimage.uniform_filter(np.where(ok, rel, 0.0), 7)
            den = ndimage.uniform_filter(ok.astype(float), 7)
            w['rel'] = np.where(ok, num / np.maximum(den, 1e-6), 0.0)
            relq.setdefault(NAMES[wname], {})[e['file']] = dict(reliability=round(float(w['rel'][ok].mean()), 3),
                                                                consistency=round(float(cons[ok].mean()), 3))
    return wq, relq


def main():
    from image_to_3d import tick
    tick('relations start-up (interpreter, imports)')
    s2, views_dir, wdir, cache, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    tag = os.path.basename(os.path.normpath(out))
    t0 = time.time()
    rec = dict(stage2=s2, views=views_dir, witnesses_dir=wdir)
    r = torch.load(os.path.join(s2, 'raw.pt'), weights_only=False)
    V, F = r['vertices'].float().numpy().astype(np.float64), r['faces'].numpy()
    pz = np.load(os.path.join(s2, 'parts.npz'))
    cells, cand, part_of, vcell = pz['cells'].astype(int), pz['cand'], pz['part_of'], pz['vcell']
    names2 = [str(x) or None for x in pz['names']]
    n = int(cand.max() + 1)
    vcand = cand[vcell]
    tcand = vcand[F[:, 0]]
    extent = float((V.max(0) - V.min(0)).max())
    vlist, fov = PS.views_of(views_dir)
    sam = PS.sam3_instances(views_dir, cache)
    vw, ras = view_entries(V, F, vlist, fov, sam, tcand)
    wq, relq = fit_witnesses(vw, wdir, views_dir, fov, extent)
    rec['reliability'] = relq
    rec['vote'] = dict(rule='reliability-weighted, judged against the drawing; reliable witnesses (mean reliability ≥ REL_HI) '
                            'contradicting each other → unclear', REL_HI=REL_HI, window_sigma=REL_SIG, jump=JUMP)
    rec['witnesses'] = {NAMES[k]: v for k, v in wq.items()}
    print('[relations] witnesses (median depth error per view, — = not voting): ' + '; '.join(
        f'{NAMES[k]} ' + ' '.join(f'{x["median_err"]:.3f}' if x.get('used') else '—' for x in v) for k, v in wq.items())
        + f' ({time.time() - t0:.0f} s)', flush=True)

    # 2 evidence per touching candidate pair
    g = np.full((34, 34, 34), -1)
    g[tuple((cells + 1).T)] = cand
    pairs, bcells = {}, {}
    for d in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
              (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]:
        a = g[1:33, 1:33, 1:33]
        b = g[1 + d[0]:33 + d[0], 1 + d[1]:33 + d[1], 1 + d[2]:33 + d[2]]
        m = (a >= 0) & (b >= 0) & (a != b)
        for (x, y, z), ca, cb in zip(np.argwhere(m).tolist(), a[m].tolist(), b[m].tolist()):
            key = (min(ca, cb), max(ca, cb))
            pairs[key] = pairs.get(key, 0) + 1
            bcells.setdefault((ca, cb), set()).add((x, y, z))
            bcells.setdefault((cb, ca), set()).add((x + d[0], y + d[1], z + d[2]))
    vn = np.asarray(trimesh.Trimesh(V, F, process=False).vertex_normals)
    cell_key = (cells[:, 0] * 32 + cells[:, 1]) * 32 + cells[:, 2]
    vkey = cell_key[vcell]
    order_ = np.argsort(vkey)
    sk = vkey[order_]

    def verts_in(cs):
        ks = np.array([(x * 32 + y) * 32 + z for x, y, z in cs])
        lo, hi = np.searchsorted(sk, ks), np.searchsorted(sk, ks, side='right')
        return np.concatenate([order_[a_:b_] for a_, b_ in zip(lo, hi)]) if len(ks) else np.zeros(0, int)

    ev = {}
    for (i, j), contact in pairs.items():
        vi, vj = verts_in(bcells.get((i, j), ())), verts_in(bcells.get((j, i), ()))
        c = dict(angle=None, concave=None)
        if len(vi) >= 5 and len(vj) >= 5:
            ni, nj = vn[vi].mean(0), vn[vj].mean(0)
            ni /= max(np.linalg.norm(ni), 1e-9)
            nj /= max(np.linalg.norm(nj), 1e-9)
            ci, cj = V[vi].mean(0), V[vj].mean(0)
            c = dict(angle=round(float(np.degrees(np.arccos(np.clip(ni @ nj, -1, 1)))), 1),
                     concave=bool(ni @ (cj - ci) > 0 and nj @ (ci - cj) > 0))
        shape = ('crease' if c['concave'] and c['angle'] >= 35 else 'smooth' if c['angle'] is not None and c['angle'] <= 15
                 else 'edge' if c['angle'] is not None else 'unknown')
        ev[(i, j)] = dict(contact=contact, crease=c, shape=shape, wit={})
    for e in vw:
        cm, pos = e['cmap'], e['pos']
        for dy, dx in ((0, 2), (2, 0)):
            A, B = cm[:R - dy, :R - dx], cm[dy:, dx:]
            ys, xs = np.nonzero((A >= 0) & (B >= 0) & (A != B))
            if not len(ys):
                continue
            y2, x2 = ys + dy, xs + dx
            ours = np.linalg.norm(pos[ys, xs] - pos[y2, x2], axis=1) < 0.02 * extent     # touching in our shape here
            ca, cb = cm[ys, xs], cm[y2, x2]
            for wname, w in e['wit'].items():
                use = ours & w['ok'][ys, xs] & w['ok'][y2, x2]
                if not use.any():
                    continue
                gap = np.linalg.norm(w['P'][ys[use], xs[use]] - w['P'][y2[use], x2[use]], axis=1)
                na, nb_ = w['nrm'][ys[use], xs[use]], w['nrm'][y2[use], x2[use]]
                turn = np.degrees(np.arccos(np.clip(np.abs((na * nb_).sum(1)), -1, 1)))
                wt = np.minimum(w['rel'][ys[use], xs[use]], w['rel'][y2[use], x2[use]])
                for a_, b_, gp_, tn, wt_ in zip(ca[use].tolist(), cb[use].tolist(), gap.tolist(), turn.tolist(), wt.tolist()):
                    key = (min(a_, b_), max(a_, b_))
                    if key in ev:
                        st = ev[key]['wit'].setdefault(wname, [[], [], []])
                        st[0].append(gp_)
                        st[1].append(tn)
                        st[2].append(wt_)

    def wstat(gaps, turns, wts):
        g, t_, w_ = np.array(gaps), np.array(turns), np.array(wts)
        if len(g) < 8 or w_.sum() < 1e-6:
            return None
        return dict(jump=round(float((w_ * (g > JUMP * extent)).sum() / w_.sum()), 3),
                    turn=round(float(np.nanmedian(t_)), 1) if np.isfinite(t_).any() else None,
                    rel=round(float(w_.mean()), 3), n=int(len(g)))

    # the vote, every witness at once, weighed by how reliable it is right there (not one model one vote): its jump share
    # weighted by its reliability; when witnesses reliable there (≥ REL_HI) contradict each other — one sees a jump, one a
    # run — the border stays unclear; a single reliable witness carries the border alone
    for key, x in ev.items():
        stats = {NAMES[w_]: wstat(*st) for w_, st in x['wit'].items()}
        del x['wit']
        seen = {k_: v_ for k_, v_ in stats.items() if v_}
        x['witness'] = seen
        if not seen:
            x['drawing'], x['witnesses_disagree'], x['support'] = 'unseen', False, None
            continue
        rel_ = {k_: v_ for k_, v_ in seen.items() if v_['rel'] >= REL_HI}
        use = rel_ or seen
        J = sum(v_['rel'] * v_['jump'] for v_ in use.values()) / max(sum(v_['rel'] for v_ in use.values()), 1e-9)
        tn = [v_['turn'] for v_ in use.values() if v_['turn'] is not None]
        split = bool(rel_ and any(v_['jump'] >= 0.5 for v_ in rel_.values()) and any(v_['jump'] <= 0.15 for v_ in rel_.values()))
        x['witnesses_disagree'] = split
        x['support'] = 'reliable' if rel_ else 'weak'
        x['drawing'] = ('unclear' if split else 'jump' if J >= 0.5
                        else 'runs on' if J <= 0.15 and (not tn or np.median(tn) <= 30) else 'unclear')
    cnt = lambda key, v: sum(1 for x in ev.values() if x[key] == v)
    rec['evidence'] = dict(pairs=len(ev), drawing={v: cnt('drawing', v) for v in ('runs on', 'jump', 'unclear', 'unseen')},
                           shape={v: cnt('shape', v) for v in ('smooth', 'crease', 'edge', 'unknown')},
                           witnesses_disagree=sum(1 for x in ev.values() if x['witnesses_disagree']),
                           decided_by_reliable=sum(1 for x in ev.values() if x.get('support') == 'reliable'),
                           decided_weakly=sum(1 for x in ev.values() if x.get('support') == 'weak'))
    print(f'[relations] evidence: {rec["evidence"]} ({time.time() - t0:.0f} s)', flush=True)

    # SAM 3 tallies (per instance: the visible pixels of each candidate inside it)
    sinst, Pcs = [], []
    for k, e in enumerate(vw):
        cm = e['cmap']
        Pcs.append(np.bincount(cm[cm >= 0], minlength=n))
        for ins in e['insts']:
            sinst.append((k, ins['score'], np.bincount(cm[ins['mask'] & (cm >= 0)], minlength=n)))
    nb = {i: set() for i in range(n)}
    for (i, j) in ev:
        nb[i].add(j)
        nb[j].add(i)

    # 3 relations on a partition (candidate → part): centres, front/behind, contacts, the witnesses' disagreements
    def relate(cpart, labels_):
        vp = cpart[vcand]
        tp = vp[F[:, 0]]
        npart_ = int(cpart.max() + 1)
        pm_all = [np.where(e['tri'] >= 0, tp[np.maximum(e['tri'], 0)], -1) for e in vw]
        cen = []
        for p in range(npart_):
            co, perw = [], {}
            for e, pm in zip(vw, pm_all):
                sel = pm == p
                if sel.sum() < 15:
                    continue
                co.append(e['pos'][sel].mean(0))
                for wname, w in e['wit'].items():
                    if w['role'] != 'relation':
                        continue
                    s_ = sel & w['ok']
                    wt = w['rel'][s_]
                    if s_.sum() >= 15 and wt.sum() > 1e-6:
                        perw.setdefault(wname, []).append(((w['P'][s_] - e['pos'][s_]) * wt[:, None]).sum(0) / wt.sum())
            if co:
                offs = {NAMES[k]: round(float(np.linalg.norm(np.mean(v, 0))) / extent, 4) for k, v in perw.items()}
                cen.append(dict(part=p, name=labels_[p], centre_ours=np.round(np.mean(co, 0), 4).tolist(),
                                offset_by_witness=offs, offset=round(float(np.median(list(offs.values()))), 4) if offs else None))
        tally = {}
        for e, pm in zip(vw, pm_all):
            # 6 px apart: right at an occlusion edge every depth map is blurred (at 2 px the witnesses split half the
            # time, 10-06)
            for dy, dx in ((0, 6), (6, 0)):
                A, B = pm[:R - dy, :R - dx], pm[dy:, dx:]
                ys, xs = np.nonzero((A >= 0) & (B >= 0) & (A != B))
                y2, x2 = ys + dy, xs + dx
                dz = e['dep'][ys, xs] - e['dep'][y2, x2]
                occl = np.abs(dz) > 0.03 * extent              # one in front of the other here (not touching)
                ys, xs, y2, x2, dz = ys[occl], xs[occl], y2[occl], x2[occl], dz[occl]
                if not len(ys):
                    continue
                a_, b_ = pm[ys, xs], pm[y2, x2]
                ours_front_a = dz < 0
                calls = {wname: (w['ok'][ys, xs] & w['ok'][y2, x2], w['d'][ys, xs] < w['d'][y2, x2],
                                 np.minimum(w['rel'][ys, xs], w['rel'][y2, x2])) for wname, w in e['wit'].items()}
                for idx in range(len(ys)):
                    key = (e['file'], int(min(a_[idx], b_[idx])), int(max(a_[idx], b_[idx])))
                    t_ = tally.setdefault(key, dict(samples=0, agree_w=0.0, tot_w=0.0, wit={}))
                    t_['samples'] += 1
                    for wname, (okw, fa, wt) in calls.items():
                        if okw[idx] and wt[idx] > 0:
                            same = bool(fa[idx] == ours_front_a[idx])
                            ww = t_['wit'].setdefault(NAMES[wname], [0.0, 0.0, 0])
                            ww[0] += wt[idx]
                            ww[1] += wt[idx] * same
                            ww[2] += 1
                            t_['tot_w'] += wt[idx]
                            t_['agree_w'] += wt[idx] * same
        order_rows = []
        for (f__, a_, b_), t_ in tally.items():
            if t_['samples'] < 10 or t_['tot_w'] < 1e-6:
                continue
            wit = {k: round(v[1] / v[0], 2) for k, v in t_['wit'].items() if v[2] >= 5 and v[0] > 1e-6}
            relw = {k: v[1] / v[0] for k, v in t_['wit'].items() if v[2] >= 5 and v[0] / v[2] >= REL_HI}
            order_rows.append(dict(view=f__, a=a_, b=b_, a_name=labels_[a_], b_name=labels_[b_], samples=t_['samples'],
                                   ours_agree_with_vote=round(t_['agree_w'] / t_['tot_w'], 3), by_witness=wit,
                                   reliable_witnesses=sorted(relw),
                                   witnesses_disagree=bool(relw and min(relw.values()) <= 0.3 and max(relw.values()) >= 0.7)))
        contacts = {}
        for (i, j), x in ev.items():
            a_, b_ = int(cpart[i]), int(cpart[j])
            if a_ == b_:
                continue
            d_ = contacts.setdefault((min(a_, b_), max(a_, b_)), dict(contact=0, on=0, jump=0))
            d_['contact'] += x['contact']
            d_['on'] += x['contact'] * (x['drawing'] == 'runs on')
            d_['jump'] += x['contact'] * (x['drawing'] == 'jump')
        contact_rows = [dict(a=a_, b=b_, a_name=labels_[a_], b_name=labels_[b_], cells=d_['contact'],
                             drawing='touching' if d_['on'] >= d_['jump'] and d_['on'] > 0 else 'apart' if d_['jump'] > d_['on'] else 'unseen')
                        for (a_, b_), d_ in contacts.items()]
        # visibility per view (stage 4's "part mask × visibility"): the share of a part's surface a view sees, and what
        # hides the rest — our mesh drawn with every part's own faces alone vs in the whole shape
        vis = []
        for p in range(npart_):
            fp = np.where(tp == p)[0]
            row = dict(part=p, name=labels_[p], views={})
            if len(fp) == 0:
                vis.append(row)
                continue
            for e, pm in zip(vw, pm_all):
                tri_alone, _, dep_alone = ras.view_faces(e['c2w'], fov, fp)
                alone = tri_alone >= 0
                if alone.sum() < 10:
                    row['views'][e['file']] = dict(seen=0.0, alone_px=int(alone.sum()))
                    continue
                shown = alone & (pm == p)
                hiders = pm[alone & (pm != p) & (pm >= 0)]
                hb = np.bincount(hiders, minlength=npart_) if len(hiders) else np.zeros(npart_, int)
                top = [dict(part=int(q), name=labels_[q], px=int(hb[q])) for q in np.argsort(-hb)[:2] if hb[q] > 0]
                row['views'][e['file']] = dict(seen=round(float(shown.sum() / alone.sum()), 3), alone_px=int(alone.sum()),
                                               hidden_by=top)
            vis.append(row)
        # the drawing's parts against ours: each kept SAM 3 instance of a view (a piece the drawing shows) laid on our
        # final parts there — the tail fin the drawing has apart that our shape lost, or grew into the body
        corr = []
        for e, pm in zip(vw, pm_all):
            sil = pm >= 0
            sil2 = ndimage.binary_dilation(sil, iterations=2)     # the cameras' fit: 1–2 px, thin struts read lost otherwise
            for ins in e['insts']:
                m = ins['mask']
                npx = int(m.sum())
                if npx < 15:
                    continue
                cov = float((m & sil2).sum()) / npx
                inside = pm[m & sil]
                hb = np.bincount(inside, minlength=npart_) if len(inside) else np.zeros(npart_, int)
                q = int(hb.argmax()) if hb.sum() else -1
                frac_of_ins = float(hb[q]) / max(int((m & sil).sum()), 1) if q >= 0 else 0.0
                part_px = int((pm == q).sum()) if q >= 0 else 0
                frac_of_part = float(hb[q]) / max(part_px, 1) if q >= 0 else 0.0
                n_parts = int((hb >= 0.15 * max(int((m & sil).sum()), 1)).sum())
                corr.append(dict(view=e['file'], word=ins['word'], score=round(ins['score'], 3), pixels=npx,
                                 covered=round(cov, 3), part=q, part_name=labels_[q] if q >= 0 else None,
                                 of_instance=round(frac_of_ins, 3), of_part=round(frac_of_part, 3), parts_over_15pct=n_parts))
        # per part: which drawing pieces it holds; two pieces the drawing keeps apart (not overlapping) inside one of
        # our parts in two views or more = grown together; a piece our shape hardly covers = lost; one spread over
        # several parts = split
        verdicts = []
        for p in range(npart_):
            # pieces of the drawing this part holds, each a sizeable share of the part there (≥ 15 %): a door, a porthole
            # or a panel line on a body is a mark on it, not a part grown into it (the shuttle's body was flagged, 10-06)
            held = [c for c in corr if c['part'] == p and c['covered'] >= 0.5 and c['of_instance'] >= 0.6
                    and 0.15 <= c['of_part'] < 0.7]
            fused_views = set()
            for e in vw:
                hv = [c for c in held if c['view'] == e['file']]
                masks = [ins['mask'] for ins in e['insts'] if any(c['word'] == ins['word'] and c['pixels'] == int(ins['mask'].sum()) for c in hv)]
                for i_ in range(len(masks)):
                    for j_ in range(i_ + 1, len(masks)):
                        inter = (masks[i_] & masks[j_]).sum() / max(min(masks[i_].sum(), masks[j_].sum()), 1)
                        if inter < 0.1:
                            fused_views.add(e['file'])
            words = sorted({c['word'] for c in held})
            ce = next((c_ for c_ in cen if c_['part'] == p), None)
            flags = []
            if len(fused_views) >= 2:
                flags.append('grown together')
            if ce and ce.get('offset') is not None and ce['offset'] > 0.08:
                flags.append('out of place')
            verdicts.append(dict(part=p, name=labels_[p], holds=words, grown_together_views=sorted(fused_views), flags=flags))
        lost = [c for c in corr if c['covered'] < 0.3]
        spread = [c for c in corr if c['covered'] >= 0.5 and c['parts_over_15pct'] >= 3]
        for c in contact_rows:
            if c['drawing'] == 'apart':
                for v_ in verdicts:
                    if v_['part'] in (c['a'], c['b']):
                        v_['flags'].append(f'touches #{c["b"] if v_["part"] == c["a"] else c["a"]} here, apart in the drawing')
        return dict(parts=cen, order=order_rows, order_disagreements=sum(1 for x in order_rows if x['ours_agree_with_vote'] < 0.5),
                    order_witnesses_split=sum(1 for x in order_rows if x['witnesses_disagree']), contacts=contact_rows,
                    visibility=vis, drawing_pieces=corr, part_verdicts=verdicts,
                    lost_pieces=[dict(view=c['view'], word=c['word'], covered=c['covered'], pixels=c['pixels']) for c in lost],
                    spread_pieces=[dict(view=c['view'], word=c['word'], parts=c['parts_over_15pct']) for c in spread])

    # 4 re-organise on all of it
    grp = part_of.copy()
    gname = {p: names2[p] if p < len(names2) else None for p in set(grp.tolist())}
    cut = {k for k, x in ev.items() if grp[k[0]] == grp[k[1]] and
           (x['drawing'] == 'jump' or (x['shape'] == 'crease' and x['drawing'] != 'runs on'))}
    cutw = {}
    for p in sorted(set(grp.tolist())):
        mem = np.where(grp == p)[0]
        if len(mem) < 2:
            continue
        for k, sc, ins in sinst:
            Pk = Pcs[k][mem]
            seen = Pk >= 20
            if seen.sum() < 2:
                continue
            fr = ins[mem] / np.maximum(Pk, 1)
            S_ = set(mem[seen & (fr >= 0.5)].tolist())
            O_ = set(mem[seen & (fr <= 0.1)].tolist())
            if not S_ or not O_ or (len(S_) + len(O_)) < 0.8 * seen.sum():
                continue
            for i in S_:
                for j in nb[i]:
                    if j in O_:
                        cutw.setdefault((min(i, j), max(i, j)), set()).add(k)
    sam_cuts = {k_ for k_, vs in cutw.items() if len(vs) >= 2}
    cut |= sam_cuts
    splits = []
    nxt = int(grp.max() + 1)
    for p in sorted(set(grp.tolist())):
        mem = set(np.where(grp == p)[0].tolist())
        comps = []
        while mem:
            c = mem.pop()
            comp, stack = {c}, [c]
            while stack:
                x = stack.pop()
                for y in nb[x]:
                    if y in mem and (min(x, y), max(x, y)) not in cut:
                        mem.discard(y)
                        comp.add(y)
                        stack.append(y)
            comps.append(comp)
        if len(comps) > 1:
            comps.sort(key=len, reverse=True)
            for comp in comps[1:]:
                grp[list(comp)] = nxt
                gname[nxt] = gname.get(p)
                nxt += 1
            splits.append(dict(part=int(p), into=len(comps), name=gname.get(p)))

    def group_apart(A, B):
        """SAM 3 instances holding one GROUP (≥ 50 % of what a view shows of it) and hardly the other (≤ 10 %), less those
        holding both — judged on whole groups (a small mark over one candidate does not keep two wing pieces apart)."""
        ap = tog = 0.0
        for k, sc, ins in sinst:
            pa, pb = Pcs[k][A].sum(), Pcs[k][B].sum()
            if pa < 20 or pb < 20:
                continue
            fa, fb = ins[A].sum() / pa, ins[B].sum() / pb
            if (fa >= 0.5 and fb <= 0.1) or (fb >= 0.5 and fa <= 0.1):
                ap += sc
            elif fa >= 0.5 and fb >= 0.5:
                tog += sc
        return max(0.0, ap - tog)

    merges, apart_memo = [], {}
    while True:
        best, gp_ = None, {}
        for (i, j), x in ev.items():
            a_, b_ = grp[i], grp[j]
            if a_ == b_:
                continue
            d_ = gp_.setdefault((min(a_, b_), max(a_, b_)), dict(on=0, jump=0, crease=0, smooth=0, contact=0))
            w_ = x['contact']
            d_['contact'] += w_
            d_['on'] += w_ * (x['drawing'] == 'runs on')
            d_['jump'] += w_ * (x['drawing'] == 'jump')
            d_['crease'] += w_ * (x['shape'] == 'crease')
            d_['smooth'] += w_ * (x['shape'] == 'smooth')
        for (a_, b_), d_ in gp_.items():
            if d_['jump'] > 0.1 * d_['contact'] or d_['crease'] > 0.3 * d_['contact']:
                continue
            sc = (d_['on'] + 0.5 * d_['smooth']) / max(d_['contact'], 1)
            if sc >= 0.5 and (best is None or sc > best[0]):
                if (a_, b_) not in apart_memo:
                    apart_memo[(a_, b_)] = group_apart(np.where(grp == a_)[0], np.where(grp == b_)[0])
                if apart_memo[(a_, b_)] == 0:
                    best = (sc, a_, b_)
        if best is None:
            break
        _, a_, b_ = best
        keep, gone = (a_, b_) if (grp == a_).sum() >= (grp == b_).sum() else (b_, a_)
        grp[grp == gone] = keep
        gname[keep] = gname.get(keep) or gname.get(gone)
        apart_memo = {k_: v_ for k_, v_ in apart_memo.items() if keep not in k_ and gone not in k_}
        merges.append(dict(into=int(keep), joined=int(gone), score=round(best[0], 2)))
    # geometry no part holds: vertices away from every structure cell → parts of their own
    dist, _ = cKDTree((cells + 0.5) / 32 - 0.5).query(V)
    orphan = dist > 1.0 / 32
    vgrp = grp[vcand]
    new_parts = 0
    if orphan.sum() >= 50:
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        fo = orphan[F].all(1)
        e_ = np.concatenate([F[fo][:, [0, 1]], F[fo][:, [1, 2]]])
        k_, labc = connected_components(sp.coo_matrix((np.ones(len(e_)), (e_[:, 0], e_[:, 1])), shape=(len(V), len(V))), directed=False)
        for c in np.where(np.bincount(labc[orphan], minlength=k_) >= 50)[0]:
            vgrp[orphan & (labc == c)] = nxt
            gname[nxt] = None
            nxt += 1
            new_parts += 1
    uniq, vpart = np.unique(vgrp, return_inverse=True)
    npart = len(uniq)
    tpart = vpart[F[:, 0]]
    cpart = np.zeros(n, int)
    for i in range(n):
        vv = vpart[vcand == i]
        if len(vv):
            cpart[i] = int(np.bincount(vv).argmax())
    labels = []
    for e in vw:
        e['pmap'] = np.where(e['tri'] >= 0, tpart[np.maximum(e['tri'], 0)], -1)
    for p in range(npart):
        best = {}
        for e in vw:
            pm = e['pmap'] == p
            if pm.sum() < 15:
                continue
            for ins in e['insts']:
                iou = (pm & ins['mask']).sum() / max((pm | ins['mask']).sum(), 1)
                if iou > best.get(ins['word'], 0):
                    best[ins['word']] = float(iou)
        w_ = max(best, key=best.get) if best else None
        sel = vpart == p
        stage2_name = gname.get(int(uniq[p]))
        if w_ and best[w_] >= 0.4:
            nm, how = w_, 'sam3'
        elif stage2_name:
            nm, how = stage2_name, 'stage 2'
        elif w_ and best[w_] >= 0.2:
            nm, how = w_, 'sam3 (weak)'
        else:
            nm, how = shape_word(V[sel][:: max(1, sel.sum() // 3000)]), 'shape'
        labels.append(dict(part=p, name=nm, how=how, iou=round(best.get(w_, 0), 3) if w_ else 0, vertices=int(sel.sum()),
                           words=[dict(word=k, iou=round(v_, 3)) for k, v_ in sorted(best.items(), key=lambda kv: -kv[1])[:3]]))
    # (user, 10-12) parts are not named after the SAM 3 noun that fitted best (a biplane's upper wing came out "canopy"):
    # each part gets an index and common attributes — part_index — the words kept as evidence only
    # REL_STRUCT=<structure.json> (structure first, 10-14): the object frame and the body line come from the drawings
    # (struct_stage.py), not from the generated shape that may be wrong; the shape's own symmetry frame is kept beside
    # for stage 6 to try; each part is named after the drawn structure it lies in
    sj = json.load(open(os.environ['REL_STRUCT'])) if os.environ.get('REL_STRUCT') and os.path.exists(os.environ['REL_STRUCT']) else None
    shape_frame = symmetry_frame(V)
    order, labels, frame = part_index(V, vpart, labels, sj['frame'] if sj else None)
    rank = np.empty(npart, int)
    rank[order] = np.arange(npart)
    vpart, cpart = rank[vpart], rank[cpart]
    tpart = vpart[F[:, 0]]
    for e in vw:
        e['pmap'] = np.where(e['tri'] >= 0, tpart[np.maximum(e['tri'], 0)], -1)
    rec['part_frame'] = frame
    rec['reorganise'] = dict(stage2_parts=int(len(set(part_of.tolist()))), cut_borders=len(cut), sam3_cut_borders=len(sam_cuts),
                             splits=splits, merges=merges, orphan_vertices=int(orphan.sum()), new_parts=new_parts, parts=npart)
    print(f'[relations] re-organise: {rec["reorganise"]["stage2_parts"]} → {npart} parts ({len(splits)} split, '
          f'{len(merges)} merges, {new_parts} new) ({time.time() - t0:.0f} s)', flush=True)
    relf = relate(cpart, [x['name'] for x in labels])
    rec['relations'] = relf
    rec['labels'] = labels
    rec['frame'] = frame
    rec['shape_frame'] = shape_frame
    rec['body_line'] = (sj['body_line'] if sj else None) or body_line(V, vpart, labels, frame)
    if sj:
        rec['structures_s'] = sj['structures']
        for x in labels:
            P_ = V[vpart == x['part']]
            best = None
            for k, st in enumerate(sj['structures']):
                lo = [min(st['x0'], st['x1']) - 0.02, st['y'] - max(st['thick'] / 2, 0.02), min(st['z0'], st['z1']) - 0.02]
                hi = [max(st['x0'], st['x1']) + 0.02, st['y'] + max(st['thick'] / 2, 0.02), max(st['z0'], st['z1']) + 0.02]
                share = float(np.all((P_ >= lo) & (P_ <= hi), 1).mean()) if len(P_) else 0.0
                if share >= 0.3 and (best is None or share > best[1]):
                    best = (f'S{k:02d}_{st["kind"]}', share)
            x['structure'] = dict(name=best[0], share=round(best[1], 2)) if best else None
    rec['seconds'] = round(time.time() - t0, 1)
    json.dump(rec, open(os.path.join(out, 'relations.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    np.savez_compressed(os.path.join(out, 'parts3.npz'), vpart=vpart.astype(np.int32), names=np.array([x['name'] for x in labels]))
    print(f'[relations] final: {sum(1 for v_ in relf["part_verdicts"] if v_["flags"])} parts flagged, '
          f'{len(relf["lost_pieces"])} lost pieces, {len(relf["spread_pieces"])} split; order disagreements {relf["order_disagreements"]}/{len(relf["order"])} '
          f'(witnesses split {relf["order_witnesses_split"]}), contacts {len(relf["contacts"])} '
          f'({sum(1 for c in relf["contacts"] if c["drawing"] == "apart")} apart in the drawing) ({time.time() - t0:.0f} s)', flush=True)

    # pictures
    # REVIEW_PICS=0 (time, 10-15): the review pictures not drawn — the step's data files are written the same
    def _pictures():
        from image_to_3d.camera import cameras as C
        from image_to_3d.camera import gt_bench as G
        cams = [c for _, c in vlist] + [C.camera(vlist[0][1], 35.0, 20.0, 0.0), C.camera(vlist[0][1], 145.0, 25.0, 0.0)]

        def tile(img):
            a = img.convert('RGBA') if isinstance(img, Image.Image) else Image.fromarray(img).convert('RGBA')
            b = Image.new('RGBA', a.size, BG + (255,))
            b.alpha_composite(a)
            return b.convert('RGB').resize((T, T))

        def mesh_row(col):
            Rd = G.Render(V.astype(np.float32), F.astype(np.int32), col.astype(np.float32))
            ims = [tile(Rd.image(c, fov)) for c in cams]
            del Rd
            torch.cuda.empty_cache()
            return ims

        def save(title, rows, name, notes=()):
            W = 6 * (T + 6) + 10
            s_ = Image.new('RGB', (W, 40 + len(rows) * (T + 34) + 21 * len(notes) + 10), (22, 22, 24))
            d = ImageDraw.Draw(s_)
            d.text((8, 6), title, font=font(20), fill='white')
            y = 40
            for lab, ims in rows:
                d.text((8, y), lab, font=font(), fill='yellow')
                for k_, im in enumerate(ims):
                    s_.paste(im, (8 + k_ * (T + 6), y + 28))
                y += T + 34
            for t_ in notes:
                d.text((8, y), t_, font=font(14), fill=(220, 220, 220))
                y += 21
            s_.save(os.path.join(out, name))
            print('[relations] picture', name, flush=True)

        def heat(x, vmax):
            h = np.zeros((R, R, 3))
            ok = np.isfinite(x)
            v = np.clip(x[ok] / vmax, 0, 1)
            h[ok] = np.stack([v, 1 - np.abs(v - 0.5) * 1.2, 1 - v], 1) * 0.9
            return (h * 255).astype(np.uint8)

        inp = ('입력 (열: 정면 / 측면 / 후면 / 톱뷰 / 비스듬히 앞 / 비스듬히 뒤)',
               [tile(Image.open(os.path.join(views_dir, e['file']))) for e in vw])
        rows = [inp]
        for wname, role in WITNESSES:
            ims = []
            for e in vw:
                w = e['wit'].get(wname)
                ims.append(tile(heat(w['err'], 0.05)) if w is not None else Image.new('RGB', (T, T), (60, 20, 20)))
            rows.append((f'{NAMES[wname]} ({"관계" if role == "relation" else "시점 내 순서"}) 깊이 차(파랑 0 → 빨강 크기의 5 %, 어두운 빨강 = 투표 제외): '
                         + ' / '.join(f'{q["median_err"]:.3f}' if q.get('used') else '제외' for q in wq[wname]), ims))
        save(f'{tag} — 1 증인: 깊이만, 시점마다 척도·이동, 점은 우리 광선 위 (투표 제외 기준 > {WQ_MAX})', rows, 'r1_증인.png')
        rows = [inp]
        for wname, role in WITNESSES:
            ims = []
            for e in vw:
                w = e['wit'].get(wname)
                if w is None:
                    ims.append(Image.new('RGB', (T, T), (60, 20, 20)))
                    continue
                h = np.zeros((R, R, 3), np.uint8)
                v = np.clip(w['rel'], 0, 1)
                h[w['ok']] = (np.stack([1 - v, v, 0.2 + 0 * v], -1)[w['ok']] * 230).astype(np.uint8)
                ims.append(tile(h))
            rows.append((f'{NAMES[wname]} 신뢰도(그림 대비: 다른 시점 물체 안에 떨어짐 × 윤곽 일치 × 자기 신뢰도) — 빨강 낮음 → 초록 높음: '
                         + ' / '.join(f'{relq[NAMES[wname]][e["file"]]["reliability"]:.2f}' if e['file'] in relq.get(NAMES[wname], {}) else '제외'
                                      for e in vw), ims))
        save(f'{tag} — 1b 증인 신뢰도: 부위마다 그림과 맞는 증인이 그 자리의 판정을 맡음 (신뢰 기준 ≥ {REL_HI})', rows, 'r1b_신뢰도.png')
        col = {'runs on': (60, 220, 90), 'jump': (255, 60, 60), 'unclear': (230, 200, 40), 'unseen': (90, 90, 90)}
        row_d = []
        for e in vw:
            cm = e['cmap']
            img = (np.asarray(Image.open(os.path.join(views_dir, e['file'])).convert('RGB').resize((R, R))) * 0.35).astype(np.uint8)
            for dy, dx in ((0, 2), (2, 0)):
                A, B = cm[:R - dy, :R - dx], cm[dy:, dx:]
                ys, xs = np.nonzero((A >= 0) & (B >= 0) & (A != B))
                for yy, xx in zip(ys, xs):
                    key = (min(int(A[yy, xx]), int(B[yy, xx])), max(int(A[yy, xx]), int(B[yy, xx])))
                    if key in ev:
                        img[yy, xx] = (255, 0, 255) if ev[key]['witnesses_disagree'] else col[ev[key]['drawing']]
            row_d.append(tile(img))
        cen = np.stack([((cells[cand == i] + 0.5) / 32 - 0.5).mean(0) for i in range(n)])
        grey = np.full((len(V), 3), 0.7)
        ims = mesh_row(grey)
        scol = {'crease': (255, 60, 60), 'smooth': (60, 220, 90), 'edge': (230, 200, 40), 'unknown': (90, 90, 90)}
        for im, c2w in zip(ims, cams):
            d = ImageDraw.Draw(im)
            uv = PS.project(cen, c2w, fov) * (T / R)
            for (i, j), x in ev.items():
                d.line([tuple(uv[i]), tuple(uv[j])], fill=scol[x['shape']], width=2)
        ed = rec['evidence']
        save(f'{tag} — 2 증거: 경계 {ed["pairs"]}쌍, 증인 투표',
             [inp, ('그림(신뢰도 가중 투표): 초록 면이 이어짐 / 빨강 깊이 끊김 / 노랑 애매 / 회색 못 봄 / 자홍 신뢰 증인끼리 엇갈림', row_d),
              ('우리 형상: 초록 매끈 / 빨강 오목하게 꺾임 / 노랑 볼록 모서리', ims)], 'r2_증거.png',
             [f'그림 {ed["drawing"]}, 신뢰 증인이 정한 경계 {ed["decided_by_reliable"]}, 약하게 정한 경계 {ed["decided_weakly"]}, '
              f'신뢰 증인끼리 엇갈림 {ed["witnesses_disagree"]}', f'형상 {ed["shape"]}'])
        before = PS.colours(part_of[vcand])
        after = PS.colours(vpart)
        changed = np.full((len(V), 3), 0.55)
        for sp_ in splits:
            changed[part_of[vcand] == sp_['part']] = (0.95, 0.6, 0.1)
        for mg in merges:
            for gid in (mg['into'], mg['joined']):
                changed[vgrp == gid] = (0.2, 0.75, 0.95)
        changed[orphan] = (0.9, 0.2, 0.9)
        ro = rec['reorganise']
        save(f'{tag} — 3 재정리: 2단계 부품 {ro["stage2_parts"]}개 → {npart}개',
             [inp, ('2단계 부품', mesh_row(before)), ('3단계 부품', mesh_row(after)),
              ('바뀐 곳: 주황 나뉨 / 하늘 합쳐짐 / 보라 부품 밖 형상 → 새 부품', mesh_row(changed))], 'r3_재정리.png',
             [f'나눔 {len(splits)} (끊은 경계 {ro["cut_borders"]}, 그중 SAM 3 {ro["sam3_cut_borders"]}), 합침 {len(merges)}, '
              f'부품 밖 형상 꼭짓점 {ro["orphan_vertices"]} → 새 부품 {new_parts}'])
        # final relations: each part's verdict colour, centres with the witnesses' offset
        vcol = np.full((len(V), 3), 0.55)
        for v_ in relf['part_verdicts']:
            fl = v_['flags']
            vcol[vpart == v_['part']] = (0.9, 0.2, 0.2) if 'grown together' in fl else (0.95, 0.6, 0.1) if fl else (0.3, 0.75, 0.35)
        ims = mesh_row(vcol)
        for im, c2w in zip(ims, cams):
            d = ImageDraw.Draw(im)
            for m in relf['parts']:
                if m['offset'] is None:
                    continue
                a_ = PS.project(np.array([m['centre_ours']]), c2w, fov)[0] * (T / R)
                d.text((a_[0] - 10, a_[1] - 7), f'{m["offset"]:.2f}', font=font(11), fill=(255, 255, 255), stroke_width=2, stroke_fill='black')
        row_l = []
        for e in vw:
            img = (np.asarray(Image.open(os.path.join(views_dir, e['file'])).convert('RGB').resize((R, R))) * 0.4).astype(np.uint8)
            im = Image.fromarray(img)
            d = ImageDraw.Draw(im)
            for c in relf['lost_pieces']:
                if c['view'] != e['file']:
                    continue
                ins = next((x for x in e['insts'] if x['word'] == c['word'] and int(x['mask'].sum()) == c['pixels']), None)
                if ins is not None:
                    ys, xs = np.nonzero(ins['mask'])
                    d.rectangle([xs.min(), ys.min(), xs.max(), ys.max()], outline=(255, 70, 70), width=2)
                    d.text((xs.min(), max(0, ys.min() - 13)), c['word'], font=font(11), fill=(255, 70, 70))
            row_l.append(im.resize((T, T)))
        flagged = [v_ for v_ in relf['part_verdicts'] if v_['flags']]
        save(f'{tag} — 4 제자리 검사(최종 부품): 문제 표시 부품 {len(flagged)}개, 그림에 있는데 형상이 거의 안 덮는 조각 {len(relf["lost_pieces"])}개',
             [inp, ('부품 판정: 초록 정상 / 빨강 그림에서 따로인 조각이 한 부품에 붙음(2시점 이상) / 주황 위치 어긋남·그림에선 떨어짐 — 숫자 = 중심 차이', ims),
              ('그림에 있는데 우리 형상이 거의 덮지 못한 조각(빨간 상자)', row_l)], 'r4_제자리.png',
             [f'#{v_["part"]} {v_["name"]}: {", ".join(v_["flags"])} — 그림 조각 {", ".join(v_["holds"][:5])}' for v_ in flagged[:8]] +
             [f'증인별 앞뒤 판정 일치율: ' + ', '.join(f'{k} {np.mean(v):.2f}' for k, v in
                                              {k: [x['by_witness'][k] for x in relf['order'] if k in x['by_witness']] for k in NAMES.values()}.items() if v)])
        ims = mesh_row(after)
        pc = np.stack([V[vpart == p].mean(0) for p in range(npart)])
        for im, c2w in zip(ims, cams):
            d = ImageDraw.Draw(im)
            uv = PS.project(pc, c2w, fov) * (T / R)
            for p in range(npart):
                d.text((uv[p][0] - 18, uv[p][1] - 8), labels[p]['id'], font=font(12), fill='white', stroke_width=2, stroke_fill='black')
        hw = {k: sum(1 for x in labels if x['how'] == k) for k in ('sam3', 'stage 2', 'sam3 (weak)', 'shape')}
        save(f'{tag} — 5 라벨·최종 관계: 부품 {npart}개 (SAM 3 {hw["sam3"]}, 2단계 이름 {hw["stage 2"]}, 약한 SAM 3 {hw["sam3 (weak)"]}, '
             f'모양 {hw["shape"]})',
             [inp, ('부품 라벨', ims)], 'r5_라벨.png',
             [', '.join(x['name'] + (f' (짝 {x["pair"]})' if x['pair'] else '') for x in labels[i:i + 4]) for i in range(0, npart, 4)] +
             [f'최종 관계: 앞뒤 순서 투표와 다름 {relf["order_disagreements"]}/{len(relf["order"])}, 증인끼리 엇갈림 '
              f'{relf["order_witnesses_split"]}, 맞닿은 쌍 {len(relf["contacts"])}'])

    if os.environ.get('REVIEW_PICS', '1') == '1':
        _pictures()
    print(f'[relations] done ({round(time.time() - t0, 1)} s)', flush=True)


if __name__ == '__main__':
    main()
