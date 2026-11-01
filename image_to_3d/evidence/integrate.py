"""Stage 4's integration — the one place the evidence about the first shape is weighed (10-26, docs/DESIGN_PLAN_1026.md
§4: stage 4 = the whole — big parts missing or wrongly there; no detail). Providers only give evidence; this file alone
decides, and its two outputs are the generator's existing ways in: the sparse structure (SS_COORDS) and per-view weights
per place (FUSE_PARTS format) for the regeneration.

Evidence per 32³ cell is one of three: present, absent, no information. A provider speaks only where it observed:
  3DGS face patch (per view: TripoSplat's surface facing that view's camera, splat.py) — present where its surface is,
      absent along the ray in front of it (the view saw through), nothing behind it
  depth witnesses (per view: VGGT-1B-Commercial — depth only, never its camera — MapAnything, DA3, MoGe-2) —
      the same, each fitted to the first shape by scale and shift
  struct_stage structures (bands, plates, contacts the drawings place, with STRUCT_CAM) — present, only for a structure
      the first shape largely lacks (under half its cells reached): its box is too coarse to say more
All of one view come from one picture: within a view the strongest word counts, never a sum. Across views and the
structure stage (separate pictures):
  present  P = 1 − Π(1 − p_g) over the groups that say present — more evidence can only raise it, never lower it
  absent   the number of views that saw the cell empty (with nothing of the same view saying present there)
Decision, once:
  add      not in the first shape, P ≥ EV_ADD and no view saw it empty — nor on any view's picture background (a
           background pixel hides nothing) — touching the shape or a piece of 3 cells or more
  remove   in the first shape, seen empty by EV_REM_VIEWS (2) views or more and P = 0 and no view agreeing it is there
  else     unchanged — present and absent both is a conflict, left to the generator (recorded)
Weights: an added cell outside a view's outline gets EV_UNSEEN_W (0.2) from that view — not seen there, not absence.
Weights per provider: 3DGS = its view's confidence (TripoSplat's silhouette fit and the depth fit's share),
witnesses = EV_WIT_W (0.5) × their depth fit's share, structures = EV_STRUCT_W (0.4).

→ <out>/structure.npz (coords32 [, coords64]), fuse.npz, integrate.json, evidence.png
usage: python -m image_to_3d.evidence.integrate <views dir> <splat dir> <witness dir> <raw.pt> <out dir> [s_fuse.npz]
"""
import glob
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
T_ADD = float(os.environ.get('EV_ADD', '0.6'))
REM_VIEWS = int(os.environ.get('EV_REM_VIEWS', '2'))
EMPTY_MIN = float(os.environ.get('EV_EMPTY_MIN', '0.5'))     # a view's word "empty" counts from this strength on
W_UNSEEN = float(os.environ.get('EV_UNSEEN_W', '0.2'))
W_WIT = float(os.environ.get('EV_WIT_W', '0.5'))
# (10-26) 0: the structure stage's cells are the structure's whole box (a glider's band: 2 046 of 32³) — voting with them
# swelled the shape (+60 cells); its "structures the first shape lacks" are recorded as a check, not counted
W_STRUCT = float(os.environ.get('EV_STRUCT_W', '0'))
EV_THIN = float(os.environ.get('EV_THIN', '3'))
SIL_TOL = int(os.environ.get('EV_SIL_TOL', '6'))      # px at 512: another view's outline widened before its background says empty      # px at 512 from the edge: 'should be there' needs ≥ 6 px wide
G = 32
WITNESSES = ('mapanything', 'da3', 'moge2')
ONLY = []                       # (every provider speaks)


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




def witness_depths(wdir, f):
    """Each witness's depth of view f at S² (None where it has none): VGGT (single view, its points' z) and the others."""
    out = {}
    gp = os.path.join(wdir, 'single', f[:-4] + '_geo.npz')
    if os.path.exists(gp):
        out['vggt'] = np.load(gp)['pts'][0][..., 2]
    for m in WITNESSES:
        p = os.path.join(wdir, 'w_' + m, f[:-4] + '.npz')
        if os.path.exists(p):
            out[m] = np.load(p)['depth']
    return {k: np.asarray(Image.fromarray(v.astype(np.float32)).resize((S, S), Image.NEAREST), np.float64) for k, v in out.items()}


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
    # (11-01) and "seen through" likewise only where the opening is wider than a line: the 3DGS face patch is speckled
    # with pinholes onto the splats' far side (the wrecking ball: 9 105 px of the front, its depth 0.24 behind ours at
    # the median) — scattered over a cell's footprint they passed MIN_PX and removed the ball's skin cells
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
    vdir, sdir, wdir, raw_pt, out = sys.argv[1:6]
    sfuse = sys.argv[6] if len(sys.argv) > 6 else None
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
    rng = np.random.default_rng(0)
    groups_present = []                      # per group (a view, or the structure stage): its present strength per cell
    empty_views = np.zeros((G, G, G), int)
    agree_any = np.zeros((G, G, G), bool)
    rec = dict(tolerance=round(tol, 4), views={})
    rows = []
    for f in real:
        pic = np.asarray(Image.open(os.path.join(vdir, f)).convert('RGBA'))
        pm = np.asarray(Image.fromarray(pic[..., 3]).resize((S, S), Image.NEAREST)) > 127
        c2w = np.array(frames[f]['transform_matrix'])
        tri, dep, _ = ZC.render(V, F, c2w, fov, S)
        mv = tri >= 0
        pres_g, empty_g, agree_g = np.zeros((G, G, G)), np.zeros((G, G, G)), np.zeros((G, G, G), bool)
        vr = {}
        maps3 = None
        # 3DGS face patch (splat.py): its scale is the picture's; shift and tilt fitted
        ev = os.path.join(sdir, f[:-4] + '_evidence.npz')
        if os.path.exists(ev) and (not ONLY or '3dgs' in ONLY):
            e = np.load(ev)
            zg, valid = e['depth'].astype(np.float64), e['valid']
            info = json.load(open(os.path.join(sdir, f[:-4] + '.json')))
            both = valid & mv & pm
            if both.sum() >= 200:
                yy, xx = np.nonzero(valid)
                by, bx = np.nonzero(both)
                p, inl = fit_plane(dep[both] - zg[both], np.stack([bx / S - 0.5, by / S - 0.5], 1), tol, rng)
                za = np.full((S, S), np.inf)
                za[valid] = zg[valid] + p[0] + p[1] * (xx / S - 0.5) + p[2] * (yy / S - 0.5)
                w = float(np.clip((info['iou'] - 0.6) / 0.3, 0, 1) * inl)
                v_ = votes(za, valid, dep, mv, pm, c2w, fov, tol)
                pres_g = np.maximum(pres_g, w * v_['present'])
                empty_g = np.maximum(empty_g, w * v_['empty'])
                agree_g |= v_['agree']
                vr['3dgs'] = dict(weight=round(w, 3), silhouette=info['iou'], fit_share=round(inl, 3), el=info['el'], pixels=v_['pixels'])
                maps3 = (zg, valid, v_['maps'], w)
        # depth witnesses (depth only): scale and shift fitted to the first shape
        for m, dw in witness_depths(wdir, f).items():
            if ONLY and m not in ONLY:
                continue
            ok = np.isfinite(dw) & (dw > 0) & mv & pm
            if ok.sum() < 200:
                continue
            s_, t_ = fit_affine(dw[ok], dep[ok], tol, rng)
            da = s_ * dw + t_
            inl = float((np.abs(da[ok] - dep[ok]) < tol).mean())
            w = W_WIT * inl
            v_ = votes(da, np.isfinite(dw) & (dw > 0), dep, mv, pm, c2w, fov, tol)
            pres_g = np.maximum(pres_g, w * v_['present'])
            empty_g = np.maximum(empty_g, w * v_['empty'])
            agree_g |= v_['agree']
            vr[m] = dict(weight=round(w, 3), fit_share=round(inl, 3), pixels=v_['pixels'])
        # one view = one picture: its own present cancels its own empty
        empty_g[pres_g > 0] = 0
        groups_present.append(pres_g)
        empty_views += (empty_g >= EMPTY_MIN).astype(int)
        agree_any |= agree_g
        rec['views'][f] = vr
        rows.append((f, pic, dep, mv, maps3, c2w))
        print(f'[integrate] {f}: ' + ', '.join(f'{k} w {v["weight"]}' for k, v in vr.items()), flush=True)
    # the structure stage's structures (bands, plates, contacts the drawings place): present
    if sfuse and os.path.exists(sfuse):
        # (a check, stage 4: a structure's box is coarse — only a structure the first shape largely lacks speaks)
        z = np.load(sfuse)
        c = np.clip(z['cells64'].astype(int) // 2, 0, G - 1)
        near = ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3)))
        sg = np.zeros((G, G, G))
        lacking = []
        for pid in np.unique(z['part']):
            cc = np.unique(c[z['part'] == pid], axis=0)
            kept = float(near[tuple(cc.T)].mean())
            if kept < 0.5 and W_STRUCT > 0:
                sg[tuple(cc.T)] = W_STRUCT
            if kept < 0.5:
                lacking.append(dict(structure=int(pid), kept=round(kept, 3), cells=len(cc)))
        groups_present.append(sg)
        rec['structures'] = dict(lacking=lacking, weight=W_STRUCT)
    P = 1 - np.prod([1 - g for g in groups_present], axis=0) if groups_present else np.zeros((G, G, G))
    # a view's picture background is seen empty too — nothing hides a background pixel (10-26: the side's 3DGS laid
    # cells beyond the wing tips, where the front picture shows background): a cell to add must fall on every other
    # view's object (its outline widened by SIL_TOL px at 512 for the cameras' error)
    cand = np.argwhere(~occ & (P >= T_ADD) & (empty_views == 0))
    sil_empty = np.zeros((G, G, G), bool)
    for f in real:
        al = np.asarray(Image.open(os.path.join(vdir, f)).convert('RGBA'))[..., 3]
        pm_ = ndimage.binary_dilation(np.asarray(Image.fromarray(al).resize((S, S), Image.NEAREST)) > 127, iterations=SIL_TOL)
        if len(cand):
            uv = project_cells(cand, np.array(frames[f]['transform_matrix']), fov).astype(int)
            ok_ = (uv[:, 0] >= 0) & (uv[:, 0] < S) & (uv[:, 1] >= 0) & (uv[:, 1] < S)
            on = np.zeros(len(cand), bool)
            on[ok_] = pm_[uv[ok_, 1], uv[ok_, 0]]
            sil_empty[tuple(cand[~on].T)] = True
    rec['add_on_background'] = int(sil_empty.sum())
    # the decision, once
    add = ~occ & (P >= T_ADD) & (empty_views == 0) & ~sil_empty
    lab, n = ndimage.label(add, structure=np.ones((3, 3, 3)))
    touch = ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3)))
    keep = [i for i in range(1, n + 1) if (lab == i).sum() >= 3 or (touch & (lab == i)).any()]
    add = np.isin(lab, keep)
    remove = occ & (empty_views >= REM_VIEWS) & (P == 0) & ~agree_any
    conflict = (P > 0) & (empty_views > 0)
    new = (occ | add) & ~remove
    rec.update(first_pass_cells=int(occ.sum()), added=int(add.sum()), removed=int(remove.sum()), conflicts=int(conflict.sum()),
               changed=bool(add.any() or remove.any()),
               rule=dict(add=f'P >= {T_ADD} and no view saw it empty', remove=f'{REM_VIEWS}+ views saw it empty, P = 0, none agree',
                         combine='within a view the strongest; across views 1 - prod(1 - p)', min_px=MIN_PX,
                         weights=dict(witness=W_WIT, structures=W_STRUCT, unseen=W_UNSEEN)))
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
            al = np.asarray(Image.open(os.path.join(vdir, f)).convert('RGBA'))[..., 3]
            pm = ndimage.binary_dilation(np.asarray(Image.fromarray(al).resize((S, S), Image.NEAREST)) > 127, iterations=4)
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
          f'({rec["conflicts"]} in conflict, left as they are)', flush=True)
    picture(os.path.join(out, 'evidence.png'), rows, add, remove, fov)


def picture(path, rows, add, remove, fov):
    T = 300
    font = label_font(15)
    canvas = Image.new('RGB', (T * 4, (T + 24) * max(len(rows), 1) + 54), 'white')
    d = ImageDraw.Draw(canvas)
    for i, (f, pic, dep, mv, maps3, c2w) in enumerate(rows):
        y = i * (T + 24) + 48
        shown = np.where(pic[..., 3:] > 127, pic[..., :3], 255).astype(np.uint8)
        canvas.paste(Image.fromarray(shown).resize((T, T)), (0, y))
        base = shade(dep, mv).astype(float)
        if maps3 is not None:
            zg, valid, (agree, should, empty), w = maps3
            canvas.paste(Image.fromarray(shade(np.where(valid, zg, 0), valid)).resize((T, T)), (T, y))
            ev = base.copy()
            for m, c in ((agree, (60, 170, 80)), (should, (220, 50, 40)), (empty, (40, 100, 230))):
                ev[m] = 0.45 * (base[m] if c[0] != 220 else 255) + 0.55 * np.array(c)
            canvas.paste(Image.fromarray(ev.astype(np.uint8)).resize((T, T)), (2 * T, y))
            d.text((4, y - 20), f'{f} — 3DGS 가중치 {w:.2f}', fill='black', font=font)
        else:
            d.text((4, y - 20), f'{f} — 3DGS 없음', fill='black', font=font)
        ch = base.copy()
        for idx, c in ((np.argwhere(add), (220, 50, 40)), (np.argwhere(remove), (40, 100, 230))):
            if len(idx):
                uv = project_cells(idx, c2w, fov).astype(int)
                for u_, v_ in uv:
                    ch[max(0, v_ - 3):v_ + 4, max(0, u_ - 3):u_ + 4] = c
        canvas.paste(Image.fromarray(ch.astype(np.uint8)).resize((T, T)), (3 * T, y))
    d.text((T + 4, 2), '3DGS 면 조각', fill='black', font=font)
    d.text((2 * T + 4, 2), '1차 형상 위 3DGS 근거: 초록 일치·빨강 있어야 함·파랑 비어 보임', fill='black', font=font)
    d.text((3 * T + 4, 22), '결정(모든 제공자): 빨강 더함·파랑 뺌', fill='black', font=font)
    canvas.save(path)


if __name__ == '__main__':
    main()
