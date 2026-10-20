"""
Stage 4's inputs for the next generation, made from stage 3 (user, 10-06; restructured 10-13: observation → structure
fix → generate again (SS_COORDS) → detail restoration → check; what part weighting or zooming makes is material for
the restoration, not the final shape).

  parts_fuse.npz   part-visibility weighting (generate_mv.py FUSE_PARTS): our parts on the 64³ grid and, per part and
                   per view, how much of that part the view sees (stage 3's visibility: the part drawn alone vs in the
                   whole shape) — a view that sees a part poorly (the biplane's top view over its lower wing) gives that
                   part's voxels little, whatever it shows of the part's edge
  structure_fixed.npz  the 32³ structure put right for SS_COORDS:
                   - observation: a cell belongs to a part (its nearest vertex) and is judged only by the views that
                     see that part (visibility ≥ S4_OBS_T, the top view included)
                   - carve, main guard (always): per cell, the drawn piece nearest it thinner than the cell as drawn →
                     the cell goes only when none of its 9 points falls on the object; else by its centre
                   - carve, auxiliary guard (S4_AUX, on by default): a centre-rule carve of a part two or more views
                     judge needs a second view's agreement — one view alone keeps the cell (marked)
                   - fill: where lost pieces (stage 3) of two views or more point at a cell, inside the outline of
                     every other view that sees the nearest part, grown from the structure
                   Both judge outlines only — an error inside every view's outline (a second head wing over the
                   cockpit, 10-13) is not caught here.
(runtime/envs/main/bin/python)
usage: stage4_prep.py <stage-2 dir (raw.pt)> <stage-3 dir (relations.json, parts3.npz)> <views_fit dir> <sam3 cache.npz> <out dir>
→ parts_fuse.npz, structure_fixed.npz, stage4_prep.json, p1_뼈대.png
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw
from image_to_3d.paths import label_font
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
from image_to_3d.parts import part_split as PS  # noqa: E402

R = PS.R
T = 300
BG = (40, 40, 44)
CARVE_TOL = float(os.environ.get('S4_TOL', '6'))          # px at 512: the cameras' fit, and a 32³ cell's own size
# (10-14 cleanup) removed the 10-06 rules' switches: S4_SKIP (the top view never carving), S4_STRUCT (carving another
# shape's structure), S4_CONS (every cell conservative), S4_OBS=0 (every main view alike) — the observation rule below
# (each cell judged by the views that see its part, per-cell thinness, the auxiliary guard) is the only one.
S4_FILL = os.environ.get('S4_FILL', '1') == '1'
S4_OUT = os.environ.get('S4_OUT', 'structure_fixed.npz')
# Observation (user, 10-13: the observation step put into the structure fix): each cell belongs to a part (stage 3), and
# is judged only by the views that SEE that part (stage 3's visibility: the part drawn alone vs in the whole shape,
# ≥ S4_OBS_T) — the top view included when it sees the part, a view that has the part hidden behind another never
# carves it (the old rule: every main view alike, the top view always out). Thin parts (rod, or < 1 % of the shape:
# struts, wires — thinner than a 32³ cell) are carved conservatively (a cell goes only when none of its 8 corners nor
# its centre falls on the object), the others by the cell's centre — replaced the same day by the per-cell main guard
# below (the part-level 'thin' is recorded only). Filling: a lost piece's cells must lie inside the outline of every
# other view that sees the nearest part there.
S4_OBS_T = float(os.environ.get('S4_OBS_T', '0.6'))
S4_AUX = os.environ.get('S4_AUX', '1') == '1'             # 0: the auxiliary guard off (the main guard alone)
S4_SOLO = os.environ.get('S4_SOLO', '0') == '1'           # 1: the old rule — a view may carve alone (thin cells, parts it alone judges)
# S4_CARVE=1 to carve; off by default (10-18, user-confirmed): no structure cell carved (the fill and the part weighting stay) — the green owl's regeneration
# came out with holes on the back, the bottom and the sides where 25 of its 2,316 cells were carved (stage 1's shape,
# solidified, had none)
S4_CARVE = os.environ.get('S4_CARVE', '0') == '1'


def local_thickness(m, rmax=48):
    """Per pixel of mask m, the diameter of the largest disc inside m that holds it (0 off m)."""
    dt = ndimage.distance_transform_edt(m)
    T = np.zeros(m.shape, np.float32)
    for r in range(1, int(min(rmax, dt.max())) + 1):
        core = dt >= r
        if not core.any():
            break
        T[ndimage.distance_transform_edt(~core) <= r] = 2 * r
    return T * m


def font(n=16):
    return label_font(n)


def main():
    from image_to_3d import tick
    tick('stage4_prep start-up (interpreter, imports)')
    s2, s3, views_dir, cache, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    tag = os.path.basename(os.path.normpath(out))
    r = torch.load(os.path.join(s2, 'raw.pt'), weights_only=False)
    V, F = r['vertices'].float().numpy().astype(np.float64), r['faces'].numpy()
    s32 = r['structure32'].numpy().astype(int)
    rel = json.load(open(os.path.join(s3, 'relations.json')))
    vpart = np.load(os.path.join(s3, 'parts3.npz'))['vpart']
    npart = int(vpart.max() + 1)
    vlist, fov = PS.views_of(views_dir)
    files_all = [f['file_path'] for f in json.load(open(os.path.join(views_dir, 'transforms.json')))['frames']]
    sam = PS.sam3_instances(views_dir, cache)
    rec = dict(stage2=s2, stage3=s3)

    # 4-1: parts at 64³ (the generator's index convention, as raw.pt coords) + per part, per view, the share seen
    c64 = np.clip(((V + 0.5) * 64).astype(int), 0, 63)
    key = (c64[:, 0] * 64 + c64[:, 1]) * 64 + c64[:, 2]
    order = np.argsort(key)
    ks, st = np.unique(key[order], return_index=True)
    cell_part = np.array([np.bincount(vpart[order[a:b]]).argmax() for a, b in zip(st, list(st[1:]) + [len(order)])])
    cells64 = np.stack([ks // 4096, (ks // 64) % 64, ks % 64], 1)
    seen = np.ones((npart, len(files_all)), np.float32)              # a view stage 3 did not measure (drawn but not real): 1
    for row in rel['relations']['visibility']:
        for k, f in enumerate(files_all):
            v = row['views'].get(f)
            if v is not None:
                seen[row['part'], k] = v['seen']
    np.savez_compressed(os.path.join(out, 'parts_fuse.npz'), cells64=cells64.astype(np.int16), part=cell_part.astype(np.int16),
                        seen=seen, files=np.array(files_all), names=np.array([x['name'] for x in rel['labels']]))
    rec['parts_fuse'] = dict(cells64=int(len(cells64)), parts=npart,
                             seen={x['name'] + f' #{x["part"]}': {f: round(float(seen[x['part'], k]), 2) for k, f in enumerate(files_all)}
                                   for x in rel['labels']})

    # 4-2 (a): the 32³ structure carved by the main views' outlines, filled where a drawn piece was lost
    cen = (s32 + 0.5) / 32 - 0.5
    objs = {}
    for fname, c2w in vlist:
        objs[fname] = np.unpackbits(sam[fname]['obj'])[:R * R].reshape(R, R).astype(bool)
    keep = np.ones(len(s32), bool)
    carved_by = {}
    corners = np.array([[dx, dy, dz] for dx in (-0.5, 0.5) for dy in (-0.5, 0.5) for dz in (-0.5, 0.5)] + [[0, 0, 0]]) / 32
    if True:
        from scipy.spatial import cKDTree
        vtree = cKDTree(V)
        cell_p = vpart[vtree.query(cen)[1]]                        # a structure cell → the part of its nearest vertex
        lab = {x['part']: x for x in rel['labels']}
        thin = np.array([lab[p_]['shape'] == 'rod' or lab[p_]['share'] < 0.01 for p_ in range(npart)])
        fidx = {f: k for k, f in enumerate(files_all)}
        judge = {p_: [f for f, _ in vlist if seen[p_, fidx[f]] >= S4_OBS_T] for p_ in range(npart)}
        rec['observation'] = dict(threshold=S4_OBS_T, judge={lab[p_]['name']: judge[p_] for p_ in range(npart)},
                                  thin=[lab[p_]['name'] for p_ in range(npart) if thin[p_]])
        # main guard (always, user 10-13): thin per CELL, not per part — where a cell falls in a view, the drawn piece
        # nearest it narrower than the cell (its local thickness < the cell's longest edge in px, below) → that view
        # judges the cell conservatively (none of its 9 points on the object), else by its centre. A big part's struts (P01: the body with the struts between the wings) are
        # kept like a thin part's.
        # auxiliary guard (only on a centre-rule carve of a part two or more views see): a second judging view must
        # agree — one view alone saying 'outside' along a wide part's edge is as likely its camera fit (the top view's
        # fit sat at 14° of its 15° limit) — the cell is kept and marked. Conservative carves and parts one view
        # judges are left to the main rule.
        n_judge = np.array([len(judge[p_]) for p_ in cell_p])
        n_cons = np.zeros(len(cen), int)
        n_cent = np.zeros(len(cen), int)
        votes = {}
        for fname, c2w in vlist:
            ob = ndimage.binary_dilation(objs[fname], iterations=int(CARVE_TOL)) if CARVE_TOL >= 1 else objs[fname]
            uv0 = PS.project(cen, c2w, fov)
            uv = uv0.astype(int)
            inb = (uv[:, 0] >= 0) & (uv[:, 0] < R) & (uv[:, 1] >= 0) & (uv[:, 1] < R)
            out_c = inb & ~ob[np.clip(uv[:, 1], 0, R - 1), np.clip(uv[:, 0], 0, R - 1)]
            on_any = np.zeros(len(cen), bool)
            span = np.zeros(len(cen))
            for off in corners:
                uvk = PS.project(cen + off, c2w, fov)
                span = np.maximum(span, np.abs(uvk - uv0).max(1))
                uk = uvk.astype(int)
                ink = (uk[:, 0] >= 0) & (uk[:, 0] < R) & (uk[:, 1] >= 0) & (uk[:, 1] < R)
                on_any |= ~ink | ob[np.clip(uk[:, 1], 0, R - 1), np.clip(uk[:, 0], 0, R - 1)]
            # the cell's size on the picture: its longest edge as drawn (not the corner-to-corner span — that is ~1.7
            # cells and called nearly every place 'thin', 10-13)
            cell_px = np.max([np.linalg.norm(PS.project(cen + e / 32, c2w, fov) - uv0, axis=1) for e in np.eye(3)], 0)
            # how thick the drawn piece NEAREST the cell is (10-13: the widest drawing within the cell's footprint
            # read only the edge band beside a cell off a wide part — every carve looked thin): per object pixel the
            # local thickness, the diameter of the largest disc inside the object holding it; the cell takes the
            # thickness at the object pixel nearest its centre
            thick = local_thickness(objs[fname])
            _, (iy, ix) = ndimage.distance_transform_edt(~objs[fname], return_indices=True)
            cy, cx = np.clip(uv[:, 1], 0, R - 1), np.clip(uv[:, 0], 0, R - 1)
            thin_here = inb & (thick[iy[cy, cx], ix[cy, cx]] < cell_px)
            sees = np.array([fname in judge[p_] for p_ in cell_p])
            v_cons = sees & thin_here & ~on_any
            v_cent = sees & ~thin_here & out_c
            votes[fname] = v_cons | v_cent
            rec['observation'].setdefault('per_view', {})[fname] = dict(
                judges=int(sees.sum()), thin_here=int((sees & thin_here).sum()), centre_out=int((sees & out_c).sum()),
                centre_out_on_wide=int(v_cent.sum()), conservative_out_on_thin=int(v_cons.sum()),
                cell_px_median=round(float(np.median(cell_px)), 1))
            n_cons += v_cons
            n_cent += v_cent
        if not S4_SOLO:
            # (structure first, user 10-14) no view carves alone: a cell goes only when two views or more say it is
            # off their drawing — one view's 'outside' (its own drawing's difference, a perspective, its camera) is
            # kept and marked; the side alone had carved 13–18 of 18–24 cells and harmed the head wing
            nv = n_cons + n_cent
            carve = nv >= 2
            saved = nv == 1
        elif S4_AUX:
            carve = (n_cons >= 1) | (n_cent >= 2) | ((n_cent == 1) & (n_judge <= 1))
            saved = (n_cent == 1) & (n_judge >= 2) & (n_cons == 0)
        else:
            carve = (n_cons >= 1) | (n_cent >= 1)
            saved = np.zeros(len(cen), bool)
        rec['observation']['aux'] = S4_AUX
        if not S4_CARVE:
            rec['observation']['carve_off'] = int(carve.sum())          # what the views would have carved, kept
            carve = np.zeros_like(carve)
        keep &= ~carve
        for fname, _ in vlist:
            carved_by[fname] = int((votes[fname] & carve).sum())
        rec['observation']['main_conservative_carves'] = int(((n_cons >= 1) & carve).sum())
        rec['observation']['aux_kept'] = int(saved.sum())
        aux_saved = saved
        rec['observation']['carved_by_part'] = {lab[p_]['name']: int((~keep & (cell_p == p_)).sum()) for p_ in range(npart)
                                                if (~keep & (cell_p == p_)).any()}
        rec['observation']['cells_by_part'] = {lab[p_]['name']: int((cell_p == p_).sum()) for p_ in range(npart)}
    occ = np.zeros((32, 32, 32), bool)
    occ[tuple(s32[keep].T)] = True
    near = ndimage.binary_dilation(occ, iterations=1)
    g = np.argwhere(np.ones((32, 32, 32), bool))
    gc = (g + 0.5) / 32 - 0.5
    added = np.zeros((32, 32, 32), bool)
    grid_p = vpart[vtree.query(gc)[1]]
    support = np.zeros((32, 32, 32), np.int16)              # how many views' lost pieces point at a cell
    per_view = {}
    filled = []
    for lp in (rel['relations']['lost_pieces'] if S4_FILL else []):
        f = lp['view']
        ins = None
        for w, sc, pk in sam[f]['insts']:
            m = np.unpackbits(pk)[:R * R].reshape(R, R).astype(bool)
            if w == lp['word'] and int(m.sum()) == lp['pixels']:
                ins = m
                break
        if ins is None:
            continue
        c2w = dict(vlist)[f]
        uv = PS.project(gc, c2w, fov).astype(int)
        inb = (uv[:, 0] >= 0) & (uv[:, 0] < R) & (uv[:, 1] >= 0) & (uv[:, 1] < R)
        sel = inb & ndimage.binary_dilation(ins, iterations=2)[np.clip(uv[:, 1], 0, R - 1), np.clip(uv[:, 0], 0, R - 1)]
        for f2, c2 in vlist:
            if f2 == f:
                continue
            ob = ndimage.binary_dilation(objs[f2], iterations=int(CARVE_TOL)) if CARVE_TOL >= 1 else objs[f2]
            uv2 = PS.project(gc, c2, fov).astype(int)
            in2 = (uv2[:, 0] >= 0) & (uv2[:, 0] < R) & (uv2[:, 1] >= 0) & (uv2[:, 1] < R)
            ok2 = in2 & ob[np.clip(uv2[:, 1], 0, R - 1), np.clip(uv2[:, 0], 0, R - 1)]
            if True:                                                # only views that see the nearest part there judge
                ok2 |= ~np.array([f2 in judge[p_] for p_ in grid_p])
            sel &= ok2
        cand_ = np.zeros((32, 32, 32), bool)
        cand_[tuple(g[sel].T)] = True
        per_view.setdefault(f, np.zeros((32, 32, 32), bool))
        per_view[f] |= cand_ & ~occ
        filled.append(dict(view=f, word=lp['word'], cells=int((cand_ & ~occ).sum())))
    # a cell is filled only when lost pieces of two views or more point at it — one view's lost piece, intersected with
    # the other views' wide outlines, made slabs (a biplane's two thin tail fins one thick block, 10-06) — and only what
    # touches the shape (grown from the structure through those cells)
    for m in per_view.values():
        support += m
    cand_ = support >= 2
    grown = cand_ & near
    for _ in range(4):
        grown = cand_ & (grown | ndimage.binary_dilation(grown))
    added = grown
    fixed = np.argwhere(occ | added)
    save = dict(coords32=fixed.astype(np.int32))
    if 'structure64' in r:
        # quality high (64³ structure): its 64³ voxels under the cells kept, and the 8 children of every cell added
        s64 = r['structure64'].numpy().astype(int)
        kept64 = s64[occ[tuple((s64 // 2).T)]]
        kids = (np.argwhere(added)[:, None, :] * 2 + np.argwhere(np.ones((2, 2, 2), bool))[None]).reshape(-1, 3)
        save['coords64'] = np.unique(np.concatenate([kept64, kids]), axis=0).astype(np.int32)
    np.savez_compressed(os.path.join(out, S4_OUT), **save)
    rec['structure_' + S4_OUT[:-4]] = rec_s = dict(source='stage 2 shape', fill=S4_FILL,
                                                   tolerance_px=CARVE_TOL)
    rec['structure'] = dict(before=int(len(s32)), carved=int((~keep).sum()), carved_by_view=carved_by, added=int(added.sum()),
                            filled_from=filled, after=int(len(fixed)), tolerance_px=CARVE_TOL, carve_views=[f for f, _ in vlist], observation=True)
    rec_s.update(rec['structure'])
    jp = os.path.join(out, 'stage4_prep.json')
    old = json.load(open(jp)) if os.path.exists(jp) and S4_OUT != 'structure_fixed.npz' else {}
    old.update(rec)
    json.dump(old, open(jp, 'w'), indent=1, ensure_ascii=False)
    print(f'[stage4] parts on 64³: {len(cells64)} cells, {npart} parts; structure {len(s32)} → carved {int((~keep).sum())} '
          f'(by view {carved_by}), added {int(added.sum())} → {len(fixed)} cells', flush=True)

    # picture: the structure's cells kept / carved / added, as small cubes under the views' cameras
    from image_to_3d.camera import cameras as C
    from image_to_3d.camera import gt_bench as G
    cams = [c for _, c in vlist] + [C.camera(vlist[0][1], 35.0, 20.0, 0.0), C.camera(vlist[0][1], 145.0, 25.0, 0.0)]
    boxes, cols = [], []
    saved_ = aux_saved
    for cs, col in ((s32[keep & ~saved_], (0.7, 0.7, 0.7)), (s32[keep & saved_], (1.0, 0.65, 0.1)), (s32[~keep], (0.95, 0.25, 0.25)),
                    (np.argwhere(added), (0.25, 0.85, 0.35))):
        for c in cs:
            boxes.append((c + 0.5) / 32 - 0.5)
            cols.append(col)
    import trimesh
    cube = trimesh.creation.box(extents=[1 / 32 * 0.9] * 3)
    cv, cf = np.asarray(cube.vertices), np.asarray(cube.faces)
    Vb = np.concatenate([cv + b for b in boxes]) if boxes else np.zeros((0, 3))
    Fb = np.concatenate([cf + k * len(cv) for k in range(len(boxes))]) if boxes else np.zeros((0, 3), int)
    Cb = np.repeat(np.array(cols), len(cv), 0)

    def tile(img):
        a = img.convert('RGBA') if isinstance(img, Image.Image) else Image.fromarray(img).convert('RGBA')
        b = Image.new('RGBA', a.size, BG + (255,))
        b.alpha_composite(a)
        return b.convert('RGB').resize((T, T))

    Rd = G.Render(Vb.astype(np.float32), Fb.astype(np.int32), Cb.astype(np.float32))
    row = [tile(Rd.image(c, fov)) for c in cams]
    del Rd
    rows2 = []
    if True:                                                         # carved cells in their part's colour
        pal = PS.colours(np.arange(npart))
        col2 = [pal[cell_p[i_]] if not keep[i_] else (0.32, 0.32, 0.34) for i_ in range(len(s32))]
        Vb2 = np.concatenate([cv + (c + 0.5) / 32 - 0.5 for c in s32])
        Fb2 = np.concatenate([cf + k * len(cv) for k in range(len(s32))])
        Cb2 = np.repeat(np.array(col2, np.float32), len(cv), 0)
        Rd2 = G.Render(Vb2.astype(np.float32), Fb2.astype(np.int32), Cb2)
        rows2 = [('깎인 칸을 부품 색으로 (어두운 회색 = 남김) — ' + ', '.join(f'{k_.split("_")[0]} {v_}' for k_, v_ in rec['observation']['carved_by_part'].items()),
                  [tile(Rd2.image(c, fov)) for c in cams])]
        del Rd2
    inp = [tile(Image.open(os.path.join(views_dir, f))) for f, _ in vlist]
    W = 6 * (T + 6) + 10
    s_ = Image.new('RGB', (W, 40 + (2 + len(rows2)) * (T + 34) + 50), (22, 22, 24))
    d = ImageDraw.Draw(s_)
    sr = rec['structure']
    d.text((8, 6), f'{tag} — 뼈대 수정{" (관측 정리: 부품마다 그 부품을 보는 시점만 판정, 가는 부품은 보수 기준)"}: '
                   f'{sr["before"]} 칸 → 깎음 {sr["carved"]} · 채움 {sr["added"]} → {sr["after"]} 칸' + f' (보조가 지킨 칸 {rec["observation"]["aux_kept"]})', font=font(20), fill='white')
    y = 40
    for lab, ims in [('입력 (열: 정면 / 측면 / 후면 / 톱뷰 / 비스듬히 앞 / 비스듬히 뒤)', inp), ('32³ 뼈대: 회색 남김 / 빨강 깎음(' + '그 부품을 보는 시점 그림의 물체 밖' + ')' + ' / 주황 보조가 지킴(한 시점만 밖)' + ' / 초록 채움(사라진 그림 조각)', row)] + rows2:
        d.text((8, y), lab, font=font(), fill='yellow')
        for k_, im in enumerate(ims):
            s_.paste(im, (8 + k_ * (T + 6), y + 28))
        y += T + 34
    d.text((8, y), f'깎은 시점별 칸 수 {sr["carved_by_view"]} (허용 {CARVE_TOL:.0f} px), 채운 조각 ' +
           ', '.join(f'{x["word"]}({x["cells"]})' for x in filled)[:120] + f' — 두 시점 이상이 가리킨 칸만 채움', font=font(14), fill=(220, 220, 220))
    pn = 'p1_뼈대.png' if S4_OUT == 'structure_fixed.npz' else f'p1_뼈대_{S4_OUT[:-4]}.png'
    s_.save(os.path.join(out, pn))
    print(f'[stage4] picture {pn}', flush=True)


if __name__ == '__main__':
    main()
