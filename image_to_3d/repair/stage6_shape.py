"""
Stage 5–6 shape steps — relations, symmetry as a small correction, the face-on cut; each step measured
against the original sheet (zoom_check.score) and recorded — kept on its own evidence (10-26: the comparison is a tool,
not the judge), a move only when it does not shear the surface (ST_SHEAR). make_asset runs it twice: stage 5 (the
detail: face-on cut — ST_SKIP=pair,centre) and stage 6 (the check and alignment: pairs, centre parts —
ST_SKIP=face-on). The four techniques the user chose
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
  moves fade out over ST_FADE near the part's border (no tear); a and b each measured
3 primitives               taken out 10-29 (thick discs where no plate was) — image_to_3d/dev/primitives.py
4 residual (ResFit's idea) the drawn thin members our shape lacks are the post-process's lines.py (a tube each, at the
                           drawing's width); holes in plates are filled by 3

No learned component.
(runtime/envs/main/bin/python)
usage: stage6_shape.py <stage-5 dir (merged.pt, merged_parts.npz, relations.json[, merge.json])> <views_fit dir> <out dir>
→ shape.pt, shape_parts.npz, shape.json
       stage6_shape.py prepare <mesh.ply> <stage-5 shape.pt> <its shape_parts.npz> <relations.json> <dir>
       stage6_shape.py export <shape.pt> <out.ply>
       stage6_shape.py follow <shape.pt> <in.ply> <out.ply>
(11-02 user) Stage 6 runs on the reduced closed surface (make_asset: after solidify and QEM — qem's hull.ply, one
single-layer mesh of 0.5–0.7 M faces in place of the generator's 6.6 M double skin): `prepare` gives that mesh stage 5's
part labels by the nearest stage-5 vertex and lays it out as a stage-5 dir; `export` writes the moved mesh; `follow`
moves another surface of the same object (the normal map's source, smooth.ply) by its nearest vertex's move.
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
ST_TOL = float(os.environ.get('ST_TOL', '0.005'))         # the mirrored shape may lose this much mean IoU at most
ST_SKIP = [k for k in os.environ.get('ST_SKIP', '').split(',') if k]   # steps whose name starts so: not tried (stage 5 / 6)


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


def prepare(mesh_ply, s5_shape, s5_parts, relations, dest):
    """mesh_ply as a stage-5 dir in dest: merged.pt (its vertices and faces), merged_parts.npz (stage 5's part of the
    nearest stage-5 vertex; plate_id carried), relations.json (copied)."""
    import shutil
    import trimesh
    from scipy.spatial import cKDTree
    os.makedirs(dest, exist_ok=True)
    m = trimesh.load(mesh_ply, force='mesh', process=False)
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    s = torch.load(s5_shape, weights_only=False)
    pz = np.load(s5_parts)
    vp = pz['vpart'].astype(np.int64)
    d, j = cKDTree(s['vertices'].float().numpy()).query(V, workers=-1)
    torch.save(dict(vertices=torch.tensor(V, dtype=torch.float32), faces=torch.tensor(F, dtype=torch.int32)),
               os.path.join(dest, 'merged.pt'))
    np.savez_compressed(os.path.join(dest, 'merged_parts.npz'), vpart=vp[j].astype(np.int32),
                        plate_id=int(pz['plate_id']) if 'plate_id' in pz else -1)
    shutil.copy2(relations, os.path.join(dest, 'relations.json'))
    print(f'[stage6] prepared {len(V):,} vertices, {len(F):,} faces with stage 5\'s parts (nearest stage-5 vertex: '
          f'p50 {float(np.median(d)):.5f}, p99 {float(np.quantile(d, 0.99)):.5f}) → {dest}', flush=True)


def export(shape_pt, out_ply):
    import trimesh
    s = torch.load(shape_pt, weights_only=False)
    trimesh.Trimesh(s['vertices'].float().numpy(), s['faces'].long().numpy(), process=False).export(out_ply)


def follow_ply(shape_pt, in_ply, out_ply):
    """in_ply moved as stage 6 moved its own mesh: each vertex by the move of the nearest of stage 6's vertices before it
    moved (`source`). → the count of vertices moved over 1e-6."""
    import trimesh
    from scipy.spatial import cKDTree
    s = torch.load(shape_pt, weights_only=False)
    Vs, Ss = s['vertices'].float().numpy().astype(np.float64), s['source'].float().numpy().astype(np.float64)
    m = trimesh.load(in_ply, force='mesh', process=False)
    V = np.asarray(m.vertices, np.float64)
    dv = Vs - Ss
    mv = np.linalg.norm(dv, axis=1) > 1e-9
    n = 0
    if mv.any():
        _, j = cKDTree(Ss).query(V, workers=-1)
        V = V + dv[j]
        n = int((np.linalg.norm(dv[j], axis=1) > 1e-6).sum())
    trimesh.Trimesh(V, np.asarray(m.faces), process=False).export(out_ply)
    print(f'[stage6] {os.path.basename(in_ply)} moved with stage 6: {n:,} vertices → {out_ply}', flush=True)
    return n


def main():
    if sys.argv[1] == 'prepare':
        return prepare(*sys.argv[2:7])
    if sys.argv[1] == 'export':
        return export(*sys.argv[2:4])
    if sys.argv[1] == 'follow':
        return follow_ply(*sys.argv[2:5])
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

    def step(name, fn):
        """One candidate change on (V, F, P), measured and recorded; kept on its own evidence, a move only when it does
        not shear the surface. One change at a time (10-15: judged in a batch, one bad move reverted the good ones)."""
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
        # (10-26) the close-up comparison is a tool, not the judge: a step its own evidence proposed is kept; the score
        # is recorded only (until 10-26: not worse, a primitive only when better) — except a move that would shear the
        # surface (the car's and the shuttle's staircase, 10-26: a part moved along its blocky border)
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

    # 3 primitives — taken out 10-29 (user): on a car it made a thick disc over the front wing (a curved panel read as
    # a plate with holes, filled 0.78) and one beside the shuttle's engine (a full plate, low support); the closing
    # (dual contouring) and the repair now fill a skin's gaps. Kept in image_to_3d/dev/primitives.py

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
        from image_to_3d.mesh.bvh import BVH
        tri = V[F[fs]]
        nn_ = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nn_ /= np.maximum(np.linalg.norm(nn_, axis=1, keepdims=True), 1e-12)
        skin = float(os.environ.get('ST_SKIN', '0.002'))
        o = torch.tensor(tri.mean(1) - nn_ * skin, dtype=torch.float32, device='cuda')
        bvh = BVH(torch.tensor(V, dtype=torch.float32, device='cuda'), torch.tensor(F, dtype=torch.int32, device='cuda'))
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
    # 2c (11-24 user: the alignment's job — a piece the drawings show joined stands joined) a piece floating free of
    # the body (0.2–45 % of the faces) whose gap no view shows — the gap's middle inside the body's outline in every
    # view, the drawing holding object along it — is moved whole along its gap to meet the body, a voxel short (a
    # rocket's fins generated apart). A gap seen outside the body somewhere is a strut's: the lines step's
    def join_move(sup):
        from scipy.spatial import cKDTree
        e_ = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
        _, lab_ = connected_components(coo_matrix((np.ones(len(e_)), (e_[:, 0], e_[:, 1])), shape=(len(V), len(V))), directed=False)
        cnt = np.bincount(lab_[F[:, 0]], minlength=lab_.max() + 1)
        body = int(np.argmax(cnt))
        bv = np.nonzero(lab_ == body)[0]
        tree = cKDTree(V[bv])
        outl = {}
        for f_, c2w_ in vl:
            tri, _, _ = ZC.render(V, F[lab_[F[:, 0]] == body], c2w_, fov, ZC.ZC_RES)
            outl[f_] = tri >= 0
        vox = 1.0 / 1024
        V2, done = V.copy(), []
        for c in np.nonzero((cnt >= 0.002 * cnt.sum()) & (cnt <= 0.45 * cnt.sum()))[0]:
            if c == body:
                continue
            cv = np.nonzero(lab_ == c)[0]
            sub = cv[:: max(1, len(cv) // 4000)]
            d, j = tree.query(V[sub])
            i = int(np.argmin(d))
            a_, b_ = V[sub[i]], V[bv[j[i]]]
            gap = float(d[i])
            if gap < 2 * vox or gap > 0.6:
                continue
            G_ = a_[None] + (b_ - a_)[None] * np.linspace(0, 1, 16)[:, None]
            hidden, drawn = True, True
            for f_, c2w_ in vl:
                uv = PS.project(G_[4:-4], c2w_, fov) * (ZC.ZC_RES / PS.R)
                u = np.clip(uv[:, 0].astype(int), 0, ZC.ZC_RES - 1)
                v = np.clip(uv[:, 1].astype(int), 0, ZC.ZC_RES - 1)
                hidden &= bool(outl[f_][v, u].all())
                drawn &= bool(drawn_at(G_, f_, c2w_).mean() >= 0.8)
            if not (hidden and drawn):
                continue
            V2[cv] += (b_ - a_) * (gap - vox) / gap
            done.append(dict(faces=int(cnt[c]), gap=round(gap, 4)))
        if not done:
            return None
        return V2, F, P, dict(summary=f'{len(done)} floating pieces whose gap no view shows joined to the body: '
                              + ', '.join(f'{x["faces"]} faces, gap {x["gap"]}' for x in done), joined=done)
    step('join pieces the drawings show joined', join_move)

    if os.environ.get('ST_FACECUT', '1') == '1':       # (10-18: 0 to leave it out — the owl's gaps traced)
        step('face-on cut', face_on_cut)

    torch.save(dict(vertices=torch.tensor(V, dtype=torch.float32), faces=torch.tensor(F, dtype=torch.int32),
                    source=torch.tensor(SRC, dtype=torch.float32)), os.path.join(out, 'shape.pt'))
    np.savez_compressed(os.path.join(out, 'shape_parts.npz'), vpart=P.astype(np.int32), plate_id=plate_id)
    json.dump(rec, open(os.path.join(out, 'shape.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(f'[stage6] → {len(V)} vertices, {len(F)} faces; steps kept {[x["step"] for x in rec["steps"] if x.get("accepted")]}', flush=True)


if __name__ == '__main__':
    main()
