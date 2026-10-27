"""
Stage 6 — relations, symmetry as a small correction, primitives; each step re-measured against the original sheet
(zoom_check.score) and kept only when it does not drop (user's acceptance rule). The four techniques the user chose
(10-14, with another AI's review) in the places decided for them — their valid parts for their purpose, not the
methods whole, implemented here (no library or model installed):

1 symmetry evidence, 1:3   every view that shows the width (front, rear, plan) measures its own drawing's mirror
                           symmetry (cameras.drawing_tilt; a plan nose up or sideways); a view says 'symmetric' at
                           ≥ ST_SYM and its word stands when the others agree — the strength e = the agreeing share
2 relations (GlobFit's idea: parts' positions and sizes made consistent once their correspondence is known)
  a pairs                  stage 3's mirror pairs: the gap between a part's centre and its partner's mirror image
                           closed by ST_PULL × e — symmetry as a small correction, not a copy (user 10-15) — split by
                           the original's support: the part the sheet holds better moves less
  b centre parts           a centre part's centre drawn toward the body line by ST_PULL × e × (1 − its support)
  c structure heights      a part lying in a drawn structure (struct_stage.py, consistent 1:3) drawn toward that
                           structure's height by ST_PULL × (1 − its support)
  moves fade out over ST_FADE near the part's border (no tear); a, b, c each re-measured
3 primitives (Light-SQ's idea, our code: a part re-made as one simple shape where that reads better)
                           planar patches with holes (filled cells < ST_FILL of the outline's) or of low support are
                           re-made from their outline by one superellipse per piece (whole, or a quarter from the inner-
                           rear corner; turn and exponent searched on a grid — round to boxy), at their own thickness;
                           what the new plate adds must be held by a view (fill_evidence, 1:3: seen alone — inside the
                           drawing; seen over our shape — our undrawn lines there go away) and contradicted by none, and
                           the score must not drop (low support alone: must rise)
4 residual (ResFit's idea) the drawn thin members our shape lacks are the post-process's lines.py (a tube each, at the
                           drawing's width); holes in plates are filled by 3
ST_MIRROR=1: the old whole mirror (half copied) as a candidate — off by default (user 10-15: not the main tool)

No learned component.
(runtime/envs/main/bin/python)
usage: stage6_shape.py <stage-5 dir (merged.pt, merged_parts.npz, relations.json[, merge.json])> <views_fit dir> <out dir>
→ shape.pt, shape_parts.npz, shape.json
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
from image_to_3d.parts import part_split as PS  # noqa: E402
from image_to_3d.parts import relations as RL  # noqa: E402

ST_SYM = float(os.environ.get('ST_SYM', '0.8'))           # a drawing's mirror IoU at which it says 'symmetric'
ST_PULL = float(os.environ.get('ST_PULL', '0.5'))         # the share of a gap a relation closes (a small correction)
ST_FADE = float(os.environ.get('ST_FADE', '0.06'))        # a part's move fades to nothing over this near its border (at least;
#                                                            10-26: twice the 32³ part cells, whose staircase border showed through at 0.02)
ST_FADE_K = float(os.environ.get('ST_FADE_K', '5'))       # (10-26) and over at least this many times the move itself
ST_SHEAR = float(os.environ.get('ST_SHEAR', '0.3'))       # (10-26) a move may shear a face's edges at most this much
ST_FILL = float(os.environ.get('ST_FILL', '0.85'))        # a plate whose cells fill less of its outline has holes
ST_TOL = float(os.environ.get('ST_TOL', '0.005'))         # the mirrored shape may lose this much mean IoU at most
ST_EPS = float(os.environ.get('ST_EPS', '0.004'))         # the kept half reaches this far over the plane
ST_T = float(os.environ.get('ST_T', '0.012'))             # primitive plate thickness
ST_SKIP = [k for k in os.environ.get('ST_SKIP', '').split(',') if k]   # (tests) steps whose name starts so: not tried
ST_CELL = 0.004


def fit_superellipse(pts, cell, axis_w=0.0):
    """The cells of one plan piece by one primitive — a superellipse |u/a|^n + |v/b|^n ≤ 1 (whole: centre, axes, turn)
    or its quarter from the piece's inner-rear corner (straight rear and inner edges, a round outer front) — the better
    by IoU of the cells. → (kind, params, iou, boundary polygon in (w, l))"""
    from scipy.optimize import minimize
    g = np.round(pts / cell).astype(int)
    lo = g.min(0) - 3
    hi = g.max(0) + 4
    W_, L_ = np.meshgrid(np.arange(lo[0], hi[0]) * cell, np.arange(lo[1], hi[1]) * cell, indexing='ij')
    occ = np.zeros(W_.shape, bool)
    occ[g[:, 0] - lo[0], g[:, 1] - lo[1]] = True

    def iou(m):
        return (m & occ).sum() / max((m | occ).sum(), 1)
    outward = 1.0 if pts[:, 0].mean() >= axis_w else -1.0
    x_in = pts[:, 0].min() if outward > 0 else pts[:, 0].max()
    y_bk = pts[:, 1].min()

    def quarter(p):
        x0, y0, a, b, n = p
        u = (W_ - x0) * outward / max(a, 1e-4)
        v = (L_ - y0) / max(b, 1e-4)
        return (u >= 0) & (v >= 0) & (np.abs(u) ** n + np.abs(v) ** n <= 1)

    def whole(p):
        cx, cy, a, b, n, t = p
        x, y = W_ - cx, L_ - cy
        u = (x * np.cos(t) + y * np.sin(t)) / max(a, 1e-4)
        v = (-x * np.sin(t) + y * np.cos(t)) / max(b, 1e-4)
        return np.abs(u) ** n + np.abs(v) ** n <= 1
    ext = np.ptp(pts, 0)
    best = None
    # a coarse search first (10-15: Nelder–Mead on the stepwise IoU stayed by its start n = 2.5 — rectangular tail
    # plates came back as ovals): turns every 5°, exponents from round (2) to boxy (20), axes from the turned extents
    # with a little slack; the best start then refined
    ns = (2.0, 3.0, 4.0, 6.0, 10.0, 20.0)
    starts = {'whole': [], 'quarter': []}
    for t in np.radians(np.arange(0, 180, 5)):
        ct, st = np.cos(t), np.sin(t)
        u = pts[:, 0] * ct + pts[:, 1] * st
        v = -pts[:, 0] * st + pts[:, 1] * ct
        cu, cv = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2
        a0, b0 = (np.ptp(u) + cell) / 2, (np.ptp(v) + cell) / 2
        cx, cy = cu * ct - cv * st, cu * st + cv * ct
        for n in ns:
            for k in (1.0, 1.06):
                prm = [cx, cy, a0 * k, b0 * k, n, t]
                starts['whole'].append((iou(whole(prm)), prm))
    for n in ns:
        for k in (1.0, 1.06):
            prm = [x_in, y_bk, ext[0] * k + cell / 2, ext[1] * k + cell / 2, n]
            starts['quarter'].append((iou(quarter(prm)), prm))
    for kind, f in (('quarter', quarter), ('whole', whole)):
        s0, p0_ = max(starts[kind], key=lambda x: x[0])
        r = minimize(lambda p: -iou(f(p)) + (0 if 1.2 <= p[4] <= 40 else 1), p0_, method='Nelder-Mead',
                     options=dict(maxiter=600, xatol=1e-4, fatol=1e-4))
        sc_, p_ = (-r.fun, r.x) if -r.fun > s0 else (s0, np.array(p0_))
        if best is None or sc_ > best[2]:
            best = (kind, p_, sc_)
    kind, p, sc = best
    t = np.linspace(0, np.pi / 2, 48)
    if kind == 'quarter':
        x0, y0, a, b, n = p
        cu, sv = np.cos(t) ** (2 / n), np.sin(t) ** (2 / n)
        poly = [(x0, y0)] + [(x0 + outward * a * u_, y0 + b * v_) for u_, v_ in zip(cu, sv)]
    else:
        cx, cy, a, b, n, th = p
        tt = np.linspace(0, 2 * np.pi, 160, endpoint=False)
        u_ = np.sign(np.cos(tt)) * np.abs(np.cos(tt)) ** (2 / n) * a
        v_ = np.sign(np.sin(tt)) * np.abs(np.sin(tt)) ** (2 / n) * b
        poly = [(cx + uu * np.cos(th) - vv * np.sin(th), cy + uu * np.sin(th) + vv * np.cos(th)) for uu, vv in zip(u_, v_)]
    return kind, [float(x) for x in p], float(sc), np.array(poly)


def plate_from_polys(polys, h, thick):
    """Plan polygons (w, l) at offset h → a thin closed plate each (fan top and bottom, side walls), plate frame."""
    verts, faces = [], []
    for poly in polys:
        c = poly.mean(0)
        n = len(poly)
        base = len(verts)
        verts += [(c[0], h + thick / 2, c[1]), (c[0], h - thick / 2, c[1])]
        verts += [(w_, h + thick / 2, l_) for w_, l_ in poly] + [(w_, h - thick / 2, l_) for w_, l_ in poly]
        for i in range(n):
            j = (i + 1) % n
            t0, t1 = base + 2 + i, base + 2 + j
            b0, b1 = base + 2 + n + i, base + 2 + n + j
            faces += [(base, t0, t1), (base + 1, b1, b0), (t0, b0, b1), (t0, b1, t1)]
    return np.array(verts, float), np.array(faces, int)


def mirrored(V, F, P, q, nrm, side):
    """The half of (V, F, P) on `side` of the plane (point q, normal nrm) kept — reaching ST_EPS over it — and its
    mirror image added."""
    s = (V - q) @ nrm * side
    keep = s >= -ST_EPS
    fk = keep[F].all(1)
    remap = -np.ones(len(V), int)
    remap[keep] = np.arange(keep.sum())
    Vk, Fk, Pk = V[keep], remap[F[fk]], P[keep]
    Vm = Vk - 2 * ((Vk - q) @ nrm)[:, None] * nrm
    return np.concatenate([Vk, Vm]), np.concatenate([Fk, Fk[:, ::-1] + len(Vk)]), np.concatenate([Pk, Pk])


def outline_iou(V, F, vl, fov, alpha):
    ras = RL.Raster(V, F)
    out = {}
    for f, c2w in vl:
        m = ras.view(c2w, fov)[0] >= 0
        out[f] = float((m & alpha[f]).sum() / max((m | alpha[f]).sum(), 1))
    del ras
    torch.cuda.empty_cache()
    return out


def support_of(V, F, P, views_dir, sheets):
    """Per part: the share of its line pixels the original holds (over the views judging it), and the score."""
    from image_to_3d.repair import zoom_check as ZC
    cmp = ZC.compare(V, F, views_dir, sheets=sheets)
    fi = ZC.face_index(cmp, len(F))
    fp = P[F[:, 0]]
    n = int(P.max()) + 1
    ln = np.zeros(n)
    un = np.zeros(n)
    np.add.at(ln, fp, fi['line'].sum(1))
    np.add.at(un, fp, fi['uns'].sum(1))
    sup = np.where(ln >= 20, 1 - un / np.maximum(ln, 1), np.nan)
    return sup, ZC.score(cmp)


def fill_evidence(V, F, keep, pv, fo, V2, F2, views_dir, sheets):
    """1:3 for what a primitive adds (10-15: a coplanar patch between landing-gear struts was filled into a disc; the
    score as a whole hardly moved): the pixels the new plate covers that the old patch did not, judged per view —
      alone     where the view sees them on their own (against the background of the rest of our shape, 2 px in):
                the drawing either has something there or not — held ≥ 0.7 inside the drawing, contradicted < 0.4
      over      where they lie over the rest of our shape (a box tail's top plate over its bottom plate): the lines —
                our unsupported lines in that window before and after (a hole's rim not drawn goes away: held at
                ≤ 0.7 of before; a filled gap draws a rim the drawing lacks: contradicted at ≥ 1.3)
    Kept when nothing visible is added, or a view holds it and none contradicts; no view able to judge → not added (no
    evidence, the generated shape stays). → (ok, per-view verdicts)"""
    from image_to_3d.repair import zoom_check as ZC
    vlist, fov = PS.views_of(views_dir)
    old = F[~keep]
    Vr, Fr = V, F[keep]
    verdict, visible, need_lines = {}, False, {}
    for fname, c2w in vlist:
        if fname not in sheets:
            sheets[fname] = ZC.sheet_lines(views_dir, fname, ZC.ZC_RES)
        alpha = sheets[fname][2]
        new_px = ZC.render(pv, fo, c2w, fov, ZC.ZC_RES)[0] >= 0
        old_px = ZC.render(V, old, c2w, fov, ZC.ZC_RES)[0] >= 0 if len(old) else np.zeros_like(new_px)
        added = new_px & ~ndimage.binary_dilation(old_px, iterations=2)
        if added.sum() < 12:
            verdict[fname] = None
            continue
        visible = True
        bg = ndimage.binary_erosion(ZC.render(Vr, Fr, c2w, fov, ZC.ZC_RES)[0] < 0, iterations=2)
        alone = added & bg
        if alone.sum() >= 12 and alone.sum() >= 0.5 * added.sum():
            c = float((alone & alpha).sum() / alone.sum())
            verdict[fname] = dict(by='alone', inside=round(c, 3), held=c >= 0.7, contra=c < 0.4)
        else:
            need_lines[fname] = ndimage.binary_dilation(added, iterations=4)
    if need_lines:
        before = {v['file']: v for v in ZC.compare(V, F, views_dir, sheets=sheets) if v['file'] in need_lines}
        after = {v['file']: v for v in ZC.compare(V2, F2, views_dir, sheets=sheets) if v['file'] in need_lines}
        for fname, W in need_lines.items():
            ub = int((before[fname]['L'] & ~before[fname]['sup'] & W).sum())
            ua = int((after[fname]['L'] & ~after[fname]['sup'] & W).sum())
            if max(ub, ua) < 12:
                verdict[fname] = None
                continue
            verdict[fname] = dict(by='lines', unsupported_before=ub, unsupported_after=ua, held=ua <= 0.7 * ub, contra=ua >= 1.3 * ub + 6)
    if not visible:
        return True, verdict
    vals = [x for x in verdict.values() if x is not None]
    return (any(x['held'] for x in vals) and not any(x['contra'] for x in vals)), verdict


def fade_weights(V, P, part, width=None):
    """1 inside the part's region, falling smoothly to 0 toward the other parts (a move without a tear). The region:
    the part's cells (a cell is the part's by majority) — then blurred over the fade width (10-26: a hard distance on
    those blocky cells, 0.02 wide for moves up to 0.02, sheared the surface into a staircase along the cells; now the
    width is at least ST_FADE_K times the move and the falloff smooth)."""
    from scipy import ndimage
    m = P == part
    if not m.any() or m.all():
        return m.astype(float)
    width = max(ST_FADE, width or 0.0)
    c = width / 4
    ij = np.floor((V - V.min(0)) / c).astype(np.int64) + 2
    tot, own = np.zeros(ij.max(0) + 3, np.int32), np.zeros(ij.max(0) + 3, np.int32)
    np.add.at(tot, tuple(ij.T), 1)
    np.add.at(own, tuple(ij[m].T), 1)
    reg = ndimage.binary_closing((tot > 0) & (own * 2 >= tot), iterations=1) & (tot > 0)
    other = (tot > 0) & ~reg
    # (only the other parts pull the weight down — empty space does not, so a thin plate still moves whole)
    w = ndimage.gaussian_filter(np.where(other, 0.0, 1.0) * 1.0, sigma=width / c / 2.5)
    w = np.where(reg, w, 0.0)
    w = ndimage.gaussian_filter(w, sigma=width / c / 5)
    # read between the cells (trilinear): a cell's value taken whole jumped at every cell border — a staircase again
    wv = ndimage.map_coordinates(w, ((V - V.min(0)) / c + 2 - 0.5).T, order=1, mode='nearest')
    hi = float(np.percentile(wv[m], 95)) if m.any() else 1.0
    return np.clip(wv / max(hi, 1e-6), 0, 1)


def frame_xyz(fr):
    p0, rt, up, fw = (np.array(fr[k], float) for k in ('centre', 'right', 'up', 'forward'))
    return p0, rt, up, fw


def main():
    s5, views_dir, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    from image_to_3d.camera import cameras as CAM
    r = torch.load(os.path.join(s5, 'merged.pt'), weights_only=False)
    V, F = r['vertices'].float().numpy().astype(np.float64), r['faces'].long().numpy()
    pz = np.load(os.path.join(s5, 'merged_parts.npz'))
    P = pz['vpart'].astype(np.int64)
    plate_id = int(pz['plate_id']) if 'plate_id' in pz else -1
    rel = json.load(open(os.path.join(s5, 'relations.json')))
    fr = rel.get('frame') or rel.get('part_frame') or RL.symmetry_frame(V)
    bl = rel.get('body_line')
    p0, rt, up, fw = frame_xyz(fr)
    vl, fov = PS.views_of(views_dir)
    labels = {x['part']: x for x in rel['labels']}
    by_id = {x['id']: x['part'] for x in rel['labels'] if 'id' in x}
    sheets = {}
    rec = dict(frame=fr, body_line=bl, steps=[])
    # 1 symmetry evidence, 1:3
    sym = {}
    for f, c2w in vl:
        lens = []
        for ax in (rt, up, fw):
            q_ = PS.project(np.stack([p0, p0 + 0.1 * ax]), c2w, fov)
            lens.append(float(np.linalg.norm(q_[1] - q_[0])))
        if lens[0] < 0.5 * max(lens):
            continue
        a_full = np.asarray(Image.open(os.path.join(views_dir, f)).convert('RGBA'))[..., 3] > 127
        _, iou = CAM.drawing_tilt(a_full, 'plan' if lens[1] < 0.5 * max(lens) else 'mirror')
        sym[f] = dict(mirror_iou=round(float(iou), 3), says=bool(iou >= ST_SYM))
    for f in sym:
        others = [sym[g]['says'] for g in sym if g != f]
        sym[f]['others_agree'] = (sum(o == sym[f]['says'] for o in others) >= len(others) / 2) if others else None
    e = (sum(1 for v in sym.values() if v['says'] and v['others_agree']) / len(sym)) if len(sym) >= 2 else 0.0
    rec['symmetry'] = dict(views=sym, strength=round(e, 3))
    print(f'[stage6] symmetry evidence {sym} → strength {e:.2f}', flush=True)

    state = {}
    # where each vertex's colour lives in the texture step's colour volume (bake.py): its place before any move here.
    # A move keeps it, a cut keeps the kept rows', a mirrored copy takes its twin's, a new plate its own place
    # (10-18: a pair move of ~10 voxels left the colour behind — the moved wing baked black)
    SRC = V.copy()

    def measure():
        state['sup'], state['score'] = support_of(V, F, P, views_dir, sheets)

    def step(name, fn, strict=False):
        """One candidate change on (V, F, P), re-measured; kept only when the score does not drop. Judged one change at
        a time (10-15: judged in a batch, one bad move reverted the good ones)."""
        nonlocal V, F, P, SRC
        if any(name.startswith(k) for k in ST_SKIP):
            print(f'[stage6] {name}: skipped (ST_SKIP)', flush=True)
            return
        if 'score' not in state:
            measure()
        res = fn(state['sup'])
        if res is None:
            return
        V2, F2, P2, info = res
        # a move returns the rows in order (the sources stay); a change of rows says where they came from (_src)
        src2 = info.pop('_src', None)
        if src2 is None:
            assert len(V2) == len(V), f'{name}: rows changed without their sources'
            src2 = SRC
        sup2, after = support_of(V2, F2, P2, views_dir, sheets)
        # relations: not worse; a primitive replaces a part — only when better (the decided rule: 'replaced only where
        # the comparison reads better')
        ok = after['total'] > state['score']['total'] + 0.001 if strict else after['total'] >= state['score']['total'] - 0.001
        if os.environ.get('ZC_ACCEPT') == 'evidence':
            # (10-26, docs/DESIGN_PLAN_1026.md §4) the close-up comparison is a tool, not the judge: a step its own evidence
            # proposed is kept; the score is recorded only — except a move that would shear the surface (the car's and
            # the shuttle's staircase, 10-26: a part moved along its blocky border)
            ok = True
            if len(V2) == len(V):
                # a move is made when it bends the surface without shearing it: per face, how far its corners move
                # apart against its longest edge (99.9th percentile) at most ST_SHEAR — the smooth fade above keeps
                # ordinary moves well under it; a piece standing on its own moves whole (no shear at all)
                dv = V2 - V
                if np.abs(dv).max() > 1e-7:
                    fd = dv[F]
                    spread = np.maximum.reduce([np.linalg.norm(fd[:, a] - fd[:, b], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))])
                    fv = V[F]
                    edge = np.maximum.reduce([np.linalg.norm(fv[:, a] - fv[:, b], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))])
                    shear = float(np.percentile(spread / np.maximum(edge, 1e-9), 99.9))
                    info['shear'] = round(shear, 3)
                    if shear > ST_SHEAR:
                        ok = False
                        info['not_made'] = f'would shear the surface ({shear:.2f} > {ST_SHEAR})'
        rec['steps'].append(dict(step=name, accepted=bool(ok), score_before=state['score']['total'], score_after=after['total'], **info))
        print(f'[stage6] {name}: {info.get("summary", "")} — score {state["score"]["total"]} → {after["total"]} → {"kept" if ok else "reverted"}', flush=True)
        if ok:
            V, F, P, SRC = V2, F2, P2, src2
            state['sup'], state['score'] = sup2, after

    to_o = lambda X: np.stack([(X - p0) @ rt, (X - p0) @ up, (X - p0) @ fw], -1)
    from_o = lambda d: d[..., 0:1] * rt + d[..., 1:2] * up + d[..., 2:3] * fw
    ST_CAP = float(os.environ.get('ST_CAP', '0.02'))          # one move at most this far (a small correction)
    cap = lambda d: d * min(1.0, ST_CAP / max(float(np.linalg.norm(d)), 1e-9))

    def moved_V(part, d, base=None):
        base = V if base is None else base
        dd = cap(d)
        return base + fade_weights(V, P, part, ST_FADE_K * float(np.linalg.norm(dd)))[:, None] * from_o(dd)[None]

    # 2a pairs (stage 3's mirror pairs of like size and shape): the gap to the partner's mirror image closed by
    # ST_PULL × e, split by support — symmetry as a small correction
    done = set()
    for p, lab in labels.items():
        q = by_id.get(lab.get('pair'))
        if e <= 0 or q is None or (q, p) in done or not (P == p).any() or not (P == q).any():
            continue
        done.add((p, q))
        np_, nq_ = int((P == p).sum()), int((P == q).sum())
        if labels[q]['shape'] != lab['shape'] or min(np_, nq_) < 0.6 * max(np_, nq_):
            continue

        def pair_move(sup, p=p, q=q):
            cp, cq = to_o(V[P == p].mean(0)), to_o(V[P == q].mean(0))
            gap = np.array([-cq[0], cq[1], cq[2]]) - cp
            if np.linalg.norm(gap) < 0.003:
                return None
            sp_, sq_ = np.nan_to_num(sup[p], nan=0.5), np.nan_to_num(sup[q], nan=0.5)
            share_p = sq_ / max(sp_ + sq_, 1e-6)
            V2 = moved_V(p, ST_PULL * e * share_p * gap)
            V2 = moved_V(q, ST_PULL * e * (1 - share_p) * np.array([gap[0], -gap[1], -gap[2]]), base=V2)
            return V2, F, P, dict(summary=f'{labels[p]["name"]} ↔ {labels[q]["name"]} drawn together (gap {np.round(gap, 3).tolist()}, share {share_p:.2f})')
        step(f'pair {labels[p]["name"]}', pair_move)

    # 2b centre parts toward the body line, the less held more
    for p, lab in labels.items():
        if e <= 0 or not bl or lab.get('side') != 'C' or not (P == p).any():
            continue

        def centre_move(sup, p=p):
            c = to_o(V[P == p].mean(0))
            dw = (bl['a'] + bl['b'] * c[2]) - c[0]
            s_ = np.nan_to_num(sup[p], nan=0.5)
            if abs(dw) < 0.003:
                return None
            return moved_V(p, np.array([ST_PULL * e * (1 - s_) * dw, 0.0, 0.0])), F, P, dict(summary=f'{labels[p]["name"]} toward the body line (dw {dw:.3f})')
        step(f'centre {lab["name"]}', centre_move)

    # 2c plate parts filling a drawn structure (a wing): toward that structure's height, the less held more. Off by
    # default (10-20 user: a shuttle's wing came out rippled — the move lifts one part of a continuous wing, ~0.7 m on
    # the 37.5 m shuttle, and the surface tears or creases where it meets the rest; smoother weights did not remove it,
    # leaving the move out did). ST_HEIGHT=1: on
    ss = (rel.get('structures_s') or []) if os.environ.get('ST_HEIGHT', '0') == '1' else []
    for p, lab in labels.items():
        st = lab.get('structure')
        if not st or lab['shape'] != 'plate' or not (P == p).any():
            continue
        k = int(st['name'][1:3])
        if k >= len(ss) or ss[k].get('odd_view') or ss[k]['kind'] not in ('band', 'line'):
            continue
        Q = V[P == p]
        span = max(ss[k]['x1'] - ss[k]['x0'], 1e-6)
        if (np.percentile(Q[:, 0], 95) - np.percentile(Q[:, 0], 5)) < 0.3 * span:
            continue                                          # a strut or a joint inside the band, not the band itself

        def height_move(sup, p=p, k=k):
            h = float(np.median(V[P == p][:, 1]))
            dh = ss[k]['y'] - h
            s_ = np.nan_to_num(sup[p], nan=0.5)
            if abs(dh) < 0.004:
                return None
            V2 = V.copy()
            dy_ = float(np.clip(ST_PULL * (1 - s_) * dh, -ST_CAP, ST_CAP))
            V2[:, 1] += fade_weights(V, P, p, ST_FADE_K * abs(dy_)) * dy_
            return V2, F, P, dict(summary=f'{labels[p]["name"]} toward S{k:02d} height (dh {dh:.3f})')
        step(f'height {lab["name"]}', height_move)

    # 3 primitives (Light-SQ's idea — split into simple pieces, each re-made as one shape): the planar patches inside
    # every part below 15 % of the shape (10-15: a tail box is one 'block' part of several plates — judged as plates it
    # never qualified): faces of one orientation (normals within 18°, both skins of a plate together) at one offset
    # (gaps under 0.01), ≥ 300 faces, thin (offsets spread < 0.02); a patch with holes (filled cells < ST_FILL of its
    # outline's) or of a part the sheet holds poorly is re-made from its outline
    if 'sup' not in state:
        measure()
    sup0 = state['sup']
    med_sup = float(np.nanmedian(sup0)) if np.isfinite(sup0).any() else 0.5
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    big_ax = np.argmax(np.abs(fn), 1)
    fn = fn * np.sign(fn[np.arange(len(fn)), big_ax])[:, None]       # one orientation for both skins
    fc = tri.mean(1)
    fpart = P[F[:, 0]]
    cand = []
    for p, lab in labels.items():
        fs_all = np.nonzero(fpart == p)[0]
        if len(fs_all) < 300 or (P == p).sum() > 0.15 * len(V):
            continue
        left = fs_all.copy()
        for _ in range(6):                                    # up to six orientations per part
            if len(left) < 300:
                break
            q = np.round(fn[left] * 4) / 4
            keys, inv_, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
            d0 = keys[np.argmax(cnt)]
            d0 = d0 / max(np.linalg.norm(d0), 1e-9)
            on = left[fn[left] @ d0 > np.cos(np.radians(18))]
            if len(on) < 300:
                break
            n_ = fn[on].mean(0)
            n_ /= np.linalg.norm(n_)
            off = fc[on] @ n_
            order = np.argsort(off)
            cuts = np.nonzero(np.diff(off[order]) > 0.01)[0] + 1
            for grp in np.split(order, cuts):
                fs = on[grp]
                if len(fs) < 300 or len(fs) > 0.02 * len(F):
                    continue                                  # (a wing half is not re-made as one plate)
                o5, o95 = np.percentile(off[grp], [5, 95])
                if o95 - o5 > 0.02:
                    continue
                c = fc[fs].mean(0)
                e1 = np.cross(n_, [1.0, 0, 0] if abs(n_[0]) < 0.9 else [0, 1.0, 0])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(n_, e1)
                uv = np.stack([(fc[fs] - c) @ e1, (fc[fs] - c) @ e2], 1)
                g = np.unique(np.round(uv / ST_CELL).astype(int), axis=0)
                lo = g.min(0)
                grid = np.zeros(tuple(g.max(0) - lo + 3), bool)
                grid[g[:, 0] - lo[0] + 1, g[:, 1] - lo[1] + 1] = True
                if np.linalg.norm(uv.max(0) - uv.min(0)) > 0.3:
                    continue                                  # a wide patch (a wing half, 0.4 across) stays as generated
                filled = ndimage.binary_fill_holes(ndimage.binary_closing(grid, iterations=2))
                fill_ratio = grid.sum() / max(filled.sum(), 1)
                low = bool(np.isfinite(sup0[p]) and sup0[p] < 0.6 * med_sup)
                if fill_ratio < ST_FILL or low:
                    cand.append(dict(p=p, faces=fs, c=c, n=n_, e1=e1, e2=e2, filled=filled, lo=lo, fill=float(fill_ratio), low=low,
                                     th=(o5 - c @ n_, o95 - c @ n_)))
            left = np.setdiff1d(left, on)
    rec['primitive_candidates'] = [dict(part=labels[x['p']]['name'], faces=int(len(x['faces'])), fill=round(x['fill'], 3), low_support=x['low']) for x in cand]
    for x in cand:
        def prim(sup, x=x):
            # the patch's faces are found again in the current mesh by their centres (earlier changes may have moved it)
            cur_c = V[F].mean(1)
            from scipy.spatial import cKDTree
            d_, idx = cKDTree(cur_c).query(fc[x['faces']])
            fs = np.unique(idx[d_ < 0.01])
            if len(fs) < 200:
                return None
            lab_, nl = ndimage.label(x['filled'])
            polys, fits = [], []
            for k in range(1, nl + 1):
                cells = np.argwhere(lab_ == k)
                if len(cells) < 30:
                    continue
                pts = (cells + x['lo'] - 1) * ST_CELL
                kind, prm, sc, poly = fit_superellipse(pts, ST_CELL, axis_w=float((p0 - x['c']) @ x['e1']))
                polys.append(poly)
                fits.append(dict(kind=kind, iou=round(sc, 3)))
            if not polys:
                return None
            thick = float(np.clip(x['th'][1] - x['th'][0], 0.006, 0.02))
            vo, fo = plate_from_polys(polys, 0.0, thick)
            pv = x['c'] + np.outer(vo[:, 0], x['e1']) + np.outer(vo[:, 1], x['n']) + np.outer(vo[:, 2], x['e2'])
            keep = np.ones(len(F), bool)
            keep[fs] = False
            used = np.zeros(len(V), bool)
            used[F[keep].ravel()] = True
            remap = -np.ones(len(V), int)
            remap[used] = np.arange(used.sum())
            V2 = np.concatenate([V[used], pv])
            F2 = np.concatenate([remap[F[keep]], fo + used.sum()])
            ok_fill, fv = fill_evidence(V, F, keep, pv, fo, V2, F2, views_dir, sheets)
            if not ok_fill:
                rec.setdefault('primitive_refused', []).append(dict(part=labels[x['p']]['name'], faces=int(len(fs)), views=fv))
                print(f'[stage6] primitive {labels[x["p"]]["name"]} ({len(fs)} faces): what it adds is not drawn where a view '
                      f'sees it alone {fv} → not made', flush=True)
                return None
            P2 = np.concatenate([P[used], np.full(len(pv), x['p'])])
            return V2, F2, P2, dict(summary=f'{labels[x["p"]]["name"]}: a plate ({len(fs)} faces, filled {x["fill"]:.2f}) re-made as {len(polys)} superellipse(s)',
                                    fits=fits, thickness=round(thick, 4), added_views=fv, _src=np.concatenate([SRC[used], pv]))
        # a plate with holes is re-made to fill them (the user's defect: the tail plate partly gone) — kept when not
        # worse; one picked for low support alone must read better
        step(f'primitive {labels[x["p"]]["name"]}', prim, strict=not x['fill'] < ST_FILL)

    # 4 the big shape against the original sheet, roughly (user 10-15: the relations only, the big shape — not the detail)
    from image_to_3d.repair import zoom_check as ZC
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    for f_, c2w_ in vl:
        if f_ not in sheets:
            sheets[f_] = ZC.sheet_lines(views_dir, f_, ZC.ZC_RES)

    def drawn_at(X, f_, c2w_):
        """Whether the drawing (3 px slack) has anything where the points fall in that view."""
        uv = PS.project(X, c2w_, fov) * (ZC.ZC_RES / PS.R)
        a_ = ndimage.binary_dilation(sheets[f_][2], iterations=3)
        u = np.clip(uv[:, 0].astype(int), 0, ZC.ZC_RES - 1)
        v = np.clip(uv[:, 1].astype(int), 0, ZC.ZC_RES - 1)
        return a_[v, u]

    def chunks(F_sub, n_min):
        """Faces of a subset in mesh-connected chunks of at least n_min faces (no speckle cut)."""
        if not len(F_sub):
            return np.zeros(0, bool)
        e = np.concatenate([F_sub[:, [0, 1]], F_sub[:, [1, 2]]])
        _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), directed=False)
        fl = lab[F_sub[:, 0]]
        return np.bincount(fl)[fl] >= n_min

    def without(drop, info):
        used = np.zeros(len(V), bool)
        used[F[~drop].ravel()] = True
        remap = -np.ones(len(V), int)
        remap[used] = np.arange(used.sum())
        return V[used], remap[F[~drop]], P[used], dict(info, _src=SRC[used])

    def sheet(fs):
        """Of faces fs, those of a THIN plate (10-18): a ray from the face's centre into the side its normal turns away
        from meets the far surface within ST_SHEET (the generator's double skin, ~0.0002 behind, skipped by starting
        ST_SKIN in) — a fin, a wing, a copy plate. A wall of a volume (an owl's head, its body's underside) meets its
        far side much further, or nothing (an inner skin facing in): not a plate, never cut — 4a and 4b were made for
        the vehicles' sheets and opened the owl's head and body (the gaps the user saw, 10-18)."""
        if os.environ.get('ST_SHEET_ONLY', '1') != '1' or not len(fs):
            return np.ones(len(fs), bool)
        import torch
        import cumesh
        tri = V[F[fs]]
        nn_ = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nn_ /= np.maximum(np.linalg.norm(nn_, axis=1, keepdims=True), 1e-12)
        skin = float(os.environ.get('ST_SKIN', '0.002'))
        o = torch.tensor(tri.mean(1) - nn_ * skin, dtype=torch.float32, device='cuda')
        bvh = cumesh.cuBVH(torch.tensor(V, dtype=torch.float32, device='cuda'), torch.tensor(F, dtype=torch.int32, device='cuda'))
        depth = bvh.ray_trace(o, torch.tensor(-nn_, dtype=torch.float32, device='cuda'))[2].cpu().numpy()
        del bvh
        torch.cuda.empty_cache()
        return np.isfinite(depth) & (depth >= 0) & (depth + skin <= float(os.environ.get('ST_SHEET', '0.03')))

    # 4a plates over a drawn gap: a plate's faces seen face-on (|normal · view| ≥ 0.85) whose place that drawing leaves
    # empty — cut in chunks of ≥ 30 faces (10-15: the tail fins generated as one over the gap between two drawn pieces);
    # thin plates only (sheet(), 10-18)
    def face_on_cut(sup):
        tri = V[F]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        c = tri.mean(1)
        drop = np.zeros(len(F), bool)
        per = {}
        # the ballot's rule (10-27 user report: the shuttle's front wheel, holes in the biplane's tail plate — cut on
        # one view's word): a face is absent only where ST_FACECUT_VIEWS (2) views have nothing drawn at it; one view
        # alone is no information
        n_out = sum((~drawn_at(c, f_, c2w_)).astype(int) for f_, c2w_ in vl)
        for f_, c2w_ in vl:
            d = -np.asarray(c2w_)[:3, 2]
            d = np.array([d[0], d[2], -d[1]])
            on = np.nonzero((np.abs(n @ d) >= 0.85) & (n_out >= int(os.environ.get('ST_FACECUT_VIEWS', '2'))))[0]
            if not len(on):
                continue
            out_ = on[~drawn_at(c[on], f_, c2w_)]
            drop[out_] = True
            per[f_] = int(len(out_))
        idx = np.nonzero(drop)[0]
        drop[idx[~sheet(idx)]] = False
        idx = np.nonzero(drop)[0]
        drop[idx[~chunks(F[idx], 30)]] = False
        if drop.sum() < 30:
            return None
        return without(drop, dict(summary=f'plate faces seen face-on where the drawing is empty: {int(drop.sum())} faces cut', per_view=per))
    if os.environ.get('ST_FACECUT', '1') == '1':       # (10-18: 0 to leave it out — the owl's gaps traced)
        step('face-on cut', face_on_cut)

    # 4b hidden copies: a horizontal plate covered from above by another of ours (≥ 90 % of its cells) whose picture in
    # all views but one (1:3) is already covered by the rest of our shape (≥ 60 % of its pixels) adds nothing a drawing asks
    # for — a copy (10-15: the front band, the head wing and the tail plate overlapping, generated once more under the
    # lower wing); removed, kept out only when the score does not drop
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    c = tri.mean(1)
    hz = np.abs(n[:, 1]) > 0.85
    # (10-27 optimisation: the candidates took ~14 s on the shuttle even with the step skipped — the evidence flow skips it)
    hz &= os.environ.get('ST_HIDDEN', '1') == '1' and not any('hidden plate'.startswith(k) for k in ST_SKIP)
    G = 0.01
    cell = np.floor(c[:, [0, 2]] / G).astype(int)
    slab = np.floor(c[:, 1] / G).astype(int)
    occ_above = {}
    for (i, k), y_ in zip(map(tuple, cell[hz]), slab[hz]):
        occ_above.setdefault((i, k), []).append(y_)
    occ_above = {k_: max(v_) for k_, v_ in occ_above.items()}
    cand = []
    for y_ in np.unique(slab[hz]):
        sel = np.nonzero(hz & (slab == y_))[0]
        if len(sel) < 100:
            continue
        cc_ = cell[sel] - cell[sel].min(0)
        grid = np.zeros(tuple(cc_.max(0) + 1), bool)
        grid[cc_[:, 0], cc_[:, 1]] = True
        lab, nl = ndimage.label(grid)
        fl = lab[cc_[:, 0], cc_[:, 1]]
        for q in range(1, nl + 1):
            fs = sel[fl == q]
            cells_q = {tuple(x) for x in cell[fs]}
            if len(cells_q) < 100:
                continue
            covered = sum(1 for k_ in cells_q if occ_above.get(k_, -10**9) >= y_ + 2) / len(cells_q)
            if covered < 0.9:
                continue
            lo = c[fs].min(0) - [0.0, 0.006, 0.0]
            hi = c[fs].max(0) + [0.0, 0.006, 0.0]
            box = np.all((c >= lo) & (c <= hi), 1) & np.isin(np.floor(c[:, 1] / G).astype(int), [y_ - 1, y_, y_ + 1])
            box &= np.array([tuple(x) in cells_q for x in cell]) if box.sum() else box
            cand.append((int(y_), c[np.nonzero(box)[0]]))
    for y_, cen_q in (cand if os.environ.get('ST_HIDDEN', '1') == '1' else []):    # (10-18: 0 to leave them out)
        def hidden(sup, cen_q=cen_q, y_=y_):
            from scipy.spatial import cKDTree
            d_, idx = cKDTree(V[F].mean(1)).query(cen_q)        # (earlier steps may have changed the mesh)
            fs = np.unique(idx[d_ < 1e-6])
            fs = fs[sheet(fs)]                                    # a copy is a thin plate; a volume's wall stays (10-18)
            if len(fs) < 100:
                return None
            rest = np.ones(len(F), bool)
            rest[fs] = False
            cov = {}
            for f_, c2w_ in vl:
                mine = ZC.render(V, F[fs], c2w_, fov, 1024)[0] >= 0
                if mine.sum() < 50:
                    continue
                other = ZC.render(V, F[rest], c2w_, fov, 1024)[0] >= 0
                cov[f_] = round(float((mine & ndimage.binary_dilation(other, iterations=2)).sum() / mine.sum()), 3)
            # 1:3 — all views but at most one find its picture covered already (the odd view's word does not stand)
            if len(cov) < 3 or sum(v_ >= 0.6 for v_ in cov.values()) < len(cov) - 1:
                rec.setdefault('hidden_plate_not_copy', []).append(dict(height=round(y_ * G, 3), faces=int(len(fs)), covered=cov))
                return None
            drop = ~rest
            return without(drop, dict(summary=f'hidden plate at height {y_ * G:+.2f} ({len(fs)} faces) — covered from above, its picture covered by the rest {cov}'))
        step(f'hidden plate {y_ * G:+.2f}', hidden)

    # (optional) the old whole mirror as a candidate
    if os.environ.get('ST_MIRROR', '0') == '1' and e > 0:
        def whole(sup):
            Vm, Fm, Pm = mirrored(V, F, P, p0, rt, 1)
            keep = (V - p0) @ rt >= -ST_EPS                       # mirrored()'s kept half; each copy takes its twin's colour
            return Vm, Fm, Pm, dict(summary='whole mirror (half copied)', _src=np.concatenate([SRC[keep], SRC[keep]]))
        step('whole mirror', whole)
    torch.save(dict(vertices=torch.tensor(V, dtype=torch.float32), faces=torch.tensor(F, dtype=torch.int32),
                    source=torch.tensor(SRC, dtype=torch.float32)), os.path.join(out, 'shape.pt'))
    np.savez_compressed(os.path.join(out, 'shape_parts.npz'), vpart=P.astype(np.int32), plate_id=plate_id)
    json.dump(rec, open(os.path.join(out, 'shape.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(f'[stage6] → {len(V)} vertices, {len(F)} faces; steps kept {[x["step"] for x in rec["steps"] if x.get("accepted")]}', flush=True)


if __name__ == '__main__':
    main()
