"""Stage 4's integration — the one place the evidence about the first shape is weighed (10-26, docs/DESIGN_PLAN_1026.md
§4: stage 4 = the whole — big parts missing or wrongly there; no detail). Providers only give evidence; this file alone
decides, and its two outputs are the generator's existing ways in: the sparse structure (SS_COORDS) and per-view weights
per place (FUSE_PARTS format) for the regeneration.

Evidence per 32³ cell is one of three: present, absent, no information. The providers are the depth witnesses, per
view (MoGe-2, MapAnything, DA3; VGGT-1B-Commercial — depth only, never its camera — as the check on MoGe-2), each
fitted to the first shape by scale and shift: present where its surface is and ours is not, absent along the ray in
front of it (the view saw through), nothing behind it. The ballot itself — who votes on what with how many ballots,
and the rule — is evidence/ballot_roles.py (11-16 user: the 3DGS face patches that voted here from 10-26 are gone;
the witnesses' ballots by role took their place).
Decision, once (ballot_roles.decide):
  add      not in the first shape: a view says present, none empty, on every view's object (a picture's background
           hides nothing), touching the shape or a piece of 3 cells or more (11-23 user: back from 11-20's two views)
  remove   in the first shape: two views or more say empty, and no ballot of any view says present or agree
  else     unchanged — unknown stays as it is
Weights: an added cell outside a view's outline gets EV_UNSEEN_W (0.2) from that view — not seen there, not absence.
The structure stage's structures (bands, plates, contacts the drawings place) do not vote (10-26: a structure's box is
too coarse — voting with them swelled the shape); those the first shape largely lacks are recorded as a check.
(11-23 user: 11-22's placement applied after the vote — evidence/placement.py — taken out: its places were the
drawings' values matched one against another — a band's length from the plan's width — not each view's own reading)
The relation rule's parts (structure stage S-3a: each view's strong reading, the parts' relations inside each view)
are applied after the vote where one END view alone draws a part at another height: its copy there out, the part's own
place filled when the first shape lacks it (11-23 user, evidence/relation.py).

→ <out>/structure.npz (coords32 [, coords64]), fuse.npz, integrate.json, evidence.png
usage: python -m image_to_3d.evidence.integrate <views dir> <witness dir> <raw.pt> <out dir> [s_fuse.npz]
"""
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

from image_to_3d.paths import label_font
from image_to_3d.repair import zoom_check as ZC

S = 512
EV_TOL = float(os.environ.get('EV_TOL', '0.03'))
MIN_PX = int(os.environ.get('EV_MIN_PX', '20'))     # ≈ 10 % of a 32³ cell's footprint at 512² (≈ 15 × 15 px): a 1–2 px outline difference says nothing about a cell
W_UNSEEN = float(os.environ.get('EV_UNSEEN_W', '0.2'))
EV_THIN = float(os.environ.get('EV_THIN', '3'))       # px at 512 from the edge: 'should be there' and 'seen through' need ≥ 6 px wide
SIL_TOL = int(os.environ.get('EV_SIL_TOL', '6'))      # px at 512: another view's outline widened before its background says empty
G = 32


def fit_plane(r, xy, tol, rng):
    """r ≈ t + gx·x + gy·y, robust (RANSAC on three pixels, least squares on the inliers)."""
    A = np.stack([np.ones(len(r)), xy[:, 0], xy[:, 1]], 1)
    best, bk = np.zeros(3), -1
    for _ in range(500):
        i = rng.choice(len(r), 3, replace=False)
        try:
            p = np.linalg.solve(A[i], r[i])
        except np.linalg.LinAlgError:
            continue
        k = int((np.abs(r - A @ p) < tol).sum())
        if k > bk:
            best, bk = p, k
    inl = np.abs(r - A @ best) < tol
    if inl.sum() >= 3:
        best = np.linalg.lstsq(A[inl], r[inl], rcond=None)[0]
    return best, float((np.abs(r - A @ best) < tol).mean())


def fit_affine(a, b, tol, rng):
    """b ≈ s·a + t, s > 0, robust — VGGT's depth (its own scale) onto the shape's."""
    best, bk = (1.0, 0.0), -1
    for _ in range(400):
        i, j = rng.choice(len(a), 2, replace=False)
        if abs(a[i] - a[j]) < 1e-6:
            continue
        s = (b[i] - b[j]) / (a[i] - a[j])
        if s <= 0:
            continue
        t = b[i] - s * a[i]
        k = int((np.abs(b - (s * a + t)) < tol).sum())
        if k > bk:
            best, bk = (s, t), k
    return best


def backproject(u, v, w, c2w, fov):
    """Pixels (u right, v down, at S²) at ray depth w → generator coordinates (zoom_check.render's camera)."""
    f = 1.0 / math.tan(fov / 2)
    xn, yn = (u + 0.5) / S * 2 - 1, 1 - (v + 0.5) / S * 2
    c = np.stack([xn * w / f, yn * w / f, -w], 1)
    W = c @ c2w[:3, :3].T + c2w[:3, 3]
    return np.stack([W[:, 0], W[:, 2], -W[:, 1]], 1)


def cells(P):
    return np.clip(((P + 0.5) * G).astype(int), 0, G - 1)


def project_cells(idx, c2w, fov):
    from image_to_3d.parts.part_split import project, R
    uv = project((idx + 0.5) / G - 0.5, c2w, fov) * (S / R)
    return uv


def shade(dep, valid):
    gy, gx = np.gradient(np.where(valid, dep, 0) * S)
    n = np.stack([-gx, -gy, np.ones_like(dep)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    L = np.array([-0.4, 0.5, 0.75]) / np.linalg.norm([-0.4, 0.5, 0.75])
    return np.where(valid[..., None], (np.clip(n @ L, 0, 1) * 0.8 + 0.2)[..., None].repeat(3, -1) * 255, 255).astype(np.uint8)


def votes(d_src, valid, dep, mv, pm, c2w, fov, tol):
    """One provider's surface d_src (generator units, on our rays) against the first shape's dep: per-cell counts of
    present (its surface where the shape has none or lies behind), agree, and seen-empty (the shape in front of it)."""
    inside = valid & pm & np.isfinite(d_src)
    agree = inside & mv & (np.abs(dep - d_src) <= tol)
    # (10-26) "should be there" only where the surface is wider than a line: a part seen edge-on (a wing from the side)
    # is a few pixels in the picture but long in depth — its depth slightly off laid cells in a row (the shuttle's,
    # the biplane's thin rods after stage 4)
    thick = ndimage.distance_transform_edt(inside) >= EV_THIN
    should = inside & thick & (~mv | (dep > d_src + tol))
    # (11-01) and "seen through" likewise only where the opening is wider than a line: pinholes scattered over a
    # cell's footprint passed MIN_PX and removed skin cells (the wrecking ball, under the 3DGS face patch of then)
    empty = inside & mv & (dep < d_src - tol)
    core = ndimage.distance_transform_edt(empty) >= EV_THIN
    empty &= ndimage.distance_transform_edt(~core) < EV_THIN
    out = {}
    for name, m in (('agree', agree), ('present', should)):
        vy, vx = np.nonzero(m)
        n_ = np.zeros((G, G, G))
        if len(vy):
            np.add.at(n_, tuple(cells(backproject(vx, vy, d_src[m], c2w, fov)).T), 1.0)
        out[name] = n_ >= MIN_PX
    vy, vx = np.nonzero(empty)
    n_ = np.zeros((G, G, G))
    if len(vy):
        d0, d1 = dep[empty], d_src[empty] - tol
        steps = int(math.ceil(float((d1 - d0).max()) * G * 2)) + 1
        for k in range(steps):
            np.add.at(n_, tuple(cells(backproject(vx, vy, d0 + (d1 - d0) * (k / max(steps - 1, 1)), c2w, fov)).T), 1.0)
    out['empty'] = n_ >= MIN_PX
    tot = max(int(inside.sum()), 1)
    out['pixels'] = dict(agree=round(agree.sum() / tot, 3), present=round(should.sum() / tot, 3), empty=round(empty.sum() / tot, 3))
    out['maps'] = (agree, should, empty)
    return out


def main():
    vdir, wdir, raw_pt, out = sys.argv[1:5]
    sfuse = sys.argv[5] if len(sys.argv) > 5 else None
    from image_to_3d.evidence import ballot_roles as BR
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    frames = {f['file_path']: f for f in meta['frames']}
    fov = float(meta['camera_angle_x'])
    real = json.load(open(os.path.join(vdir, 'views.json')))['real']
    raw = torch.load(raw_pt, weights_only=False)
    V, F = raw['vertices'].float().numpy().astype(np.float64), raw['faces'].numpy()
    occ = np.zeros((G, G, G), bool)
    if 'structure32' in raw:
        occ[tuple(np.asarray(raw['structure32']).astype(int).T)] = True
    else:
        occ[tuple((np.asarray(raw['structure64']).astype(int) // 2).T)] = True
    tol = EV_TOL * float((V.max(0) - V.min(0)).max())
    views = {}                               # per view: camera, our depth, our mask, its picture's
    rec = dict(tolerance=round(tol, 4), views={})
    rows = []
    # every picture's outline holds an added cell (widened by SIL_TOL px at 512 for the cameras' error): a view's
    # picture background is seen empty too — nothing hides a background pixel
    idx = np.argwhere(np.ones((G, G, G), bool))
    insil = np.ones(len(idx), bool)
    for f in real:
        pic = np.asarray(Image.open(os.path.join(vdir, f)).convert('RGBA'))
        pm = np.asarray(Image.fromarray(pic[..., 3]).resize((S, S), Image.NEAREST)) > 127
        c2w = np.array(frames[f]['transform_matrix'])
        tri, dep, _ = ZC.render(V, F, c2w, fov, S)
        mv = tri >= 0
        views[f] = (c2w, dep, mv, pm)
        rows.append((f, pic, dep, mv, c2w))
        uv = project_cells(idx, c2w, fov).astype(int)
        ok_ = (uv[:, 0] >= 0) & (uv[:, 0] < S) & (uv[:, 1] >= 0) & (uv[:, 1] < S)
        on = np.zeros(len(idx), bool)
        on[ok_] = ndimage.binary_dilation(pm, iterations=SIL_TOL)[uv[ok_, 1], uv[ok_, 0]]
        insil &= on
        # (a record: each witness's original run, the share of its depth within the tolerance of the first shape's)
        vr = {}
        for m in ('vggt', 'mapanything', 'da3', 'moge2'):
            da = BR.fitted(wdir, m, 'orig', f, dep, mv & pm, tol, S)
            if da is not None:
                ok = np.isfinite(da) & mv & pm
                vr[m] = dict(fit_share=round(float((np.abs(da[ok] - dep[ok]) < tol).mean()), 3))
        rec['views'][f] = vr
        print(f'[integrate] {f}: depth fit share ' + ', '.join(f'{k} {v["fit_share"]}' for k, v in vr.items()), flush=True)
    # the structure stage's structures (bands, plates, contacts the drawings place): a check, not a vote
    if sfuse and os.path.exists(sfuse):
        z = np.load(sfuse)
        c = np.clip(z['cells64'].astype(int) // 2, 0, G - 1)
        near = ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3)))
        lacking = []
        for pid in np.unique(z['part']):
            cc = np.unique(c[z['part'] == pid], axis=0)
            kept = float(near[tuple(cc.T)].mean())
            if kept < 0.5:
                lacking.append(dict(structure=int(pid), kept=round(kept, 3), cells=len(cc)))
        rec['structures'] = dict(lacking=lacking)
    # the decision, once
    remove, add, rec['ballot'] = BR.decide(views, wdir, occ, insil.reshape((G, G, G)), fov, tol)
    # (11-23 user) the relation rule's parts: a part one end view alone draws at another height — its copy there out,
    # its own place filled when the first shape lacks it (evidence/relation.py)
    from image_to_3d.evidence import relation as RL
    remove, add, rec['relation'] = RL.apply(occ, remove, add, views, fov, os.path.dirname(sfuse) if sfuse else '', MIN_PX,
                                            insil.reshape((G, G, G)))
    new = (occ | add) & ~remove
    rec.update(first_pass_cells=int(occ.sum()), added=int(add.sum()), removed=int(remove.sum()),
               unknown=rec['ballot']['unknown_cells'], changed=bool(add.any() or remove.any()),
               rule=dict(add='a view present, none empty, in every outline, touching the shape or 3+ cells',
                         remove='2+ views empty, no ballot present or agree', min_px=MIN_PX, unseen_weight=W_UNSEEN))
    save = dict(coords32=np.argwhere(new).astype(np.int32))
    if 'structure64' in raw:
        s64 = np.asarray(raw['structure64']).astype(int)
        kept = s64[new[tuple((s64 // 2).T)]]
        kids = (np.argwhere(add)[:, None, :] * 2 + np.argwhere(np.ones((2, 2, 2), bool))[None]).reshape(-1, 3)
        save['coords64'] = np.unique(np.concatenate([kept, kids]), axis=0).astype(np.int32)
    np.savez_compressed(os.path.join(out, 'structure.npz'), **save)
    ai = np.argwhere(add)
    if len(ai):
        seen = np.ones((len(ai), len(real)), np.float32)
        for j, f in enumerate(real):
            pm = ndimage.binary_dilation(views[f][3], iterations=4)
            uv = project_cells(ai, np.array(frames[f]['transform_matrix']), fov).astype(int)
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < S) & (uv[:, 1] >= 0) & (uv[:, 1] < S)
            ins = np.zeros(len(ai), bool)
            ins[ok] = pm[uv[ok, 1], uv[ok, 0]]
            seen[~ins, j] = W_UNSEEN
        c64 = (ai[:, None, :] * 2 + np.argwhere(np.ones((2, 2, 2), bool))[None]).reshape(-1, 3)
        np.savez_compressed(os.path.join(out, 'fuse.npz'), cells64=c64.astype(np.int16), part=np.repeat(np.arange(len(ai)), 8).astype(np.int32),
                            seen=seen, files=np.array(real))
    json.dump(rec, open(os.path.join(out, 'integrate.json'), 'w'), indent=1, ensure_ascii=False)
    print(f'[integrate] decision: {rec["first_pass_cells"]} cells → +{rec["added"]} −{rec["removed"]} '
          f'({rec["unknown"]} unknown, left as they are)', flush=True)
    picture(os.path.join(out, 'evidence.png'), rows, add, remove, fov)


def picture(path, rows, add, remove, fov):
    T = 300
    font = label_font(15)
    canvas = Image.new('RGB', (T * 3, (T + 24) * max(len(rows), 1) + 30), 'white')
    d = ImageDraw.Draw(canvas)
    for i, (f, pic, dep, mv, c2w) in enumerate(rows):
        y = i * (T + 24) + 24
        shown = np.where(pic[..., 3:] > 127, pic[..., :3], 255).astype(np.uint8)
        canvas.paste(Image.fromarray(shown).resize((T, T)), (0, y))
        base = shade(dep, mv).astype(float)
        canvas.paste(Image.fromarray(base.astype(np.uint8)).resize((T, T)), (T, y))
        ch = base.copy()
        for idx, c in ((np.argwhere(add), (220, 50, 40)), (np.argwhere(remove), (40, 100, 230))):
            if len(idx):
                uv = project_cells(idx, c2w, fov).astype(int)
                for u_, v_ in uv:
                    ch[max(0, v_ - 3):v_ + 4, max(0, u_ - 3):u_ + 4] = c
        canvas.paste(Image.fromarray(ch.astype(np.uint8)).resize((T, T)), (2 * T, y))
        d.text((4, y - 20), f, fill='black', font=font)
    d.text((T + 4, 2), '1차 형상', fill='black', font=font)
    d.text((2 * T + 4, 2), '결정: 빨강 더함·파랑 뺌', fill='black', font=font)
    canvas.save(path)


if __name__ == '__main__':
    main()
