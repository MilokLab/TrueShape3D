"""
Stage 5, step 1 — repair candidates; nothing is changed here (user 10-14: detect sensitively, repair only on concrete
evidence, accept a repair only when re-measured better).

Stage 5 repairs the shape's TOPOLOGY where the evidence says it is wrong — merge, carve, drop. Symmetry, the body line
and primitive shapes are stage 6's; thin lines and frames are the post-process's lines.py (user 10-14, the nine jobs
that had piled up in repair_merge.py sorted back to their stages).

Per stage-3 part of our shape:
  position     stage 3's verdicts (out of place, grown together …)
  extra        in the views that see the part well (stage-3 visibility ≥ 0.6), the share of its visible pixels off the
               drawing (widened 3 px) — a part the drawings do not hold
  duplicate    one thing read twice (a biplane's head wing on the old, turned stage 0: a plate where the top view puts
               it and one at the height the front gives). Geometry first, then the drawings decide:
                 both parts flat (thinnest spread < CD_FLAT of the longest), their planes parallel, apart along the
                 normal (≥ CD_DH) and close (≤ CD_GAP), overlapping in their plane (≥ 0.5 of the smaller) — two plates
                 stacked over one footprint, of like size (the smaller's in-plane cells ≥ CD_AREA of the larger's —
                 10-14: a small piece under the tail box's plate is not the plate read twice). Touching body blocks (10-14: 21 / 19 false suspicions on the new stage 0)
                 are not flat; two real stacked wings are, and that is what the drawings tell apart:
                 every view seeing the pair edge-on (the plates' normal across its picture) votes — each plate's
                 own share of the drawing where nothing else of our shape is drawn (rest of the shape rendered,
                 those pixels left out; < 30 px left = the view abstains):
                   'two'  both plates drawn (≥ CD_OWN each) — two things, as a biplane's wings in the front view
                   'one'  one drawn (≥ CD_OWN) and the other not (< 0.5) — one thing read twice; the vote names
                          the plate the drawing lacks
                 (the drawing widened CD_TOL px: the cameras' fit error — a wing drawn a few pixels off is still drawn)
                 1:3 — no view decides alone: duplicate = 'one' from at least two views NAMING THE SAME PLATE (10-14:
                 a front saying the lower plate is missing and a rear saying the upper one is are no agreement — a
                 biplane's two wings) and 'two' from none, or both
                 parts 'out of place' in stage 3 and 'two' from none (a plate hidden inside another part's band abstains
                 in every view — stage 3's witnesses are then the evidence)
                 With the drawn structures (struct_stage.py, carried by stage 3 as relations.structures_s): two
                 structures at the two heights over the footprint veto the merge; one counts for it (10-14)
  floating     pieces of our shape (26-connected on 64³) apart from the main body

(runtime/envs/main/bin/python)
usage: candidates.py <stage-2 dir (raw.pt)> <stage-3 dir> <views_fit dir> <out dir>
→ candidates.json
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
from image_to_3d.parts import part_split as PS  # noqa: E402
from image_to_3d.parts import relations as RL  # noqa: E402

CD_GAP = float(os.environ.get('CD_GAP', '0.12'))          # the two plates this close (unit cube) …
CD_DH = float(os.environ.get('CD_DH', '0.03'))            # … and this far apart along their normal
CD_FLAT = float(os.environ.get('CD_FLAT', '0.3'))         # flat: thinnest spread / longest below this
CD_PAR = float(os.environ.get('CD_PAR', '0.9'))           # parallel planes: |n1 · n2| above this
CD_AREA = float(os.environ.get('CD_AREA', '0.3'))         # like size: smaller / larger in-plane cells
CD_OWN = float(os.environ.get('CD_OWN', '0.7'))           # a plate counts as drawn in a view at this own share
CD_TOL = int(os.environ.get('CD_TOL', '3'))               # px at 512: the drawing widened for the own share
CD_EXTRA = float(os.environ.get('CD_EXTRA', '0.3'))       # this share of a well-seen part's pixels off the drawing


def flat_of(P):
    """(flatness, unit normal, centre) of a point set: thinnest spread over the longest, the thinnest direction."""
    c = P.mean(0)
    ev, vec = np.linalg.eigh(np.cov((P - c).T))
    return float(np.sqrt(max(ev[0], 0) / max(ev[2], 1e-12))), vec[:, 0], c


def view_dir(c2w):
    """The camera's looking direction in the mesh frame (render frame = (x, −z, y) of the mesh)."""
    d = -np.asarray(c2w)[:3, 2]
    return np.array([d[0], d[2], -d[1]])


def main():
    s2, s3, views_dir, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    r = torch.load(os.path.join(s2, 'raw.pt'), weights_only=False)
    V = r['vertices'].float().numpy().astype(np.float64)
    F = r['faces'].numpy()
    vpart = np.load(os.path.join(s3, 'parts3.npz'))['vpart']
    rel = json.load(open(os.path.join(s3, 'relations.json')))
    labels = {x['part']: x for x in rel['labels']}
    verd = {v['part']: v['flags'] for v in rel['relations']['part_verdicts']}
    seen = {row['part']: row['views'] for row in rel['relations'].get('visibility', [])}
    fr = rel.get('frame') or rel.get('part_frame') or RL.symmetry_frame(V)
    p0, rt, up, fw = (np.array(fr[k]) for k in ('centre', 'right', 'up', 'forward'))
    Vo = np.stack([(V - p0) @ rt, (V - p0) @ up, (V - p0) @ fw], 1)
    vl, fov = PS.views_of(views_dir)
    alpha = {}
    for fname, _ in vl:
        a_ = np.asarray(Image.open(os.path.join(views_dir, fname)).convert('RGBA').resize((PS.R, PS.R)))[..., 3] > 127
        alpha[fname] = a_
    parts = {}
    for p, lab in labels.items():
        m = vpart == p
        if m.sum() < 30:
            continue
        q = V[m][:: max(1, m.sum() // 4000)]
        fl, n, c = flat_of(q)
        ext = np.percentile(Vo[m], [5, 95], 0)
        parts[lab['name']] = dict(part=p, shape=lab['shape'], side=lab.get('side'), vertices=int(m.sum()), flat=round(fl, 3),
                                  normal=n.round(4).tolist(), centre=c.round(4).tolist(), position=verd.get(p, []),
                                  extent=dict(폭=ext[:, 0].round(3).tolist(), 높이=ext[:, 1].round(3).tolist(), 길이=ext[:, 2].round(3).tolist()))
    alpha_w = {k: ndimage.binary_dilation(v, iterations=CD_TOL) for k, v in alpha.items()}
    tp = vpart[F[:, 0]]
    ras = RL.Raster(V, F)
    # extra: a well-seen part's visible pixels off the drawing
    extra = []
    for fname, c2w in vl:
        tri, _, _ = ras.view(c2w, fov)
        a_ = ndimage.binary_dilation(alpha[fname], iterations=3)
        pm = np.where(tri >= 0, tp[np.maximum(tri, 0)], -1)
        for nm, P_ in parts.items():
            sv = (seen.get(P_['part'], {}).get(fname) or {}).get('seen') or 0
            vis = pm == P_['part']
            if sv < 0.6 or vis.sum() < 50:
                continue
            off = float((vis & ~a_).sum() / vis.sum())
            P_.setdefault('off_drawing', {})[fname[:13]] = round(off, 3)
            if off > CD_EXTRA:
                extra.append(dict(part=nm, view=fname, off_drawing=round(off, 3)))
    # duplicates: flat parallel plates stacked over one footprint, the drawings deciding
    names = [n for n in parts if parts[n]['flat'] < CD_FLAT]
    trees = {n: cKDTree(V[vpart == parts[n]['part']][::5]) for n in names}
    dups = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = parts[a], parts[b]
            na, nb = np.array(A['normal']), np.array(B['normal'])
            if abs(na @ nb) < CD_PAR:
                continue
            n = na
            off = abs((np.array(A['centre']) - np.array(B['centre'])) @ n)
            if off < CD_DH:
                continue
            gap = float(trees[a].query(trees[b].data, k=1)[0].min())
            if gap > CD_GAP:
                continue
            # overlap in the plane: both parts' points on a 0.01 grid in the plane's own axes
            e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            cells = []
            for P_ in (A, B):
                Q = V[vpart == P_['part']]
                cells.append(set(map(tuple, np.floor(np.stack([Q @ e1, Q @ e2], 1) / 0.01).astype(int))))
            ov = len(cells[0] & cells[1]) / max(min(len(cells[0]), len(cells[1])), 1)
            area = min(len(cells[0]), len(cells[1])) / max(len(cells[0]), len(cells[1]), 1)
            if ov < 0.5 or area < CD_AREA:
                continue
            # the drawings: views seeing the pair edge-on
            pair = np.isin(tp, [A['part'], B['part']])
            rest = RL.Raster(V, F[~pair]) if (~pair).any() else None
            votes = {}
            for fname, c2w in vl:
                if abs(view_dir(c2w) @ n) > 0.5:
                    continue                                       # sees the plates face-on: cannot tell heights apart
                rt_tri = rest.view(c2w, fov)[0] if rest is not None else np.full((PS.R, PS.R), -1)
                free = rt_tri < 0
                own = []
                for P_ in (A, B):
                    fm = np.nonzero(tp == P_['part'])[0]
                    tri_p, _, _ = ras.view_faces(c2w, fov, fm)
                    fp = (tri_p >= 0) & free
                    own.append(None if fp.sum() < 30 else float((fp & alpha_w[fname]).sum() / fp.sum()))
                if None in own:
                    votes[fname[:13]] = dict(vote='abstain', own=own)
                    continue
                hi_, lo_ = max(own), min(own)
                vote = 'two' if lo_ >= CD_OWN else ('one' if hi_ >= CD_OWN and lo_ < 0.5 else 'unclear')
                votes[fname[:13]] = dict(vote=vote, own=[round(x, 3) for x in own])
                if vote == 'one':
                    votes[fname[:13]]['missing'] = [a, b][int(np.argmin(own))]
            del rest
            torch.cuda.empty_cache()
            missing = [v['missing'] for v in votes.values() if v['vote'] == 'one']
            agree = len(missing) >= 2 and len(set(missing)) == 1
            conflict = len(set(missing)) > 1
            twos = sum(v['vote'] == 'two' for v in votes.values())
            both_out = 'out of place' in A['position'] and 'out of place' in B['position']
            # the drawn structures (struct_stage.py, via stage 3): horizontal structures over the pair's footprint near
            # each plate's height — two of them say two things (a biplane's wings: never merge), one says one thing read
            # twice (a vote for), none says nothing
            s_heights = None
            if rel.get('structures_s'):
                P_a, P_b = V[vpart == A['part']], V[vpart == B['part']]
                fx0, fx1 = min(P_a[:, 0].min(), P_b[:, 0].min()), max(P_a[:, 0].max(), P_b[:, 0].max())
                fz0, fz1 = min(P_a[:, 2].min(), P_b[:, 2].min()), max(P_a[:, 2].max(), P_b[:, 2].max())
                near = lambda y: [st for st in rel['structures_s'] if st['kind'] in ('band', 'line')
                                  and min(st['x0'], st['x1']) < fx1 and max(st['x0'], st['x1']) > fx0
                                  and min(st['z0'], st['z1']) < fz1 and max(st['z0'], st['z1']) > fz0 and abs(st['y'] - y) < 0.03]
                ha, hb = float(np.median(P_a[:, 1])), float(np.median(P_b[:, 1]))
                na, nb_ = near(ha), near(hb)
                s_heights = dict(at_a=len(na), at_b=len(nb_), same=bool(na and nb_ and any(x is y for x in na for y in nb_)))
            s_two = bool(s_heights and s_heights['at_a'] and s_heights['at_b'] and not s_heights['same'])
            s_one = bool(s_heights and (bool(s_heights['at_a']) != bool(s_heights['at_b']) or s_heights['same']))
            verdict = twos == 0 and not conflict and not s_two and (agree or both_out or s_one)
            dups.append(dict(parts=[a, b], offset=round(off, 3), gap=round(gap, 3), plane_overlap=round(ov, 2), area_ratio=round(area, 2),
                             missing=missing[0] if agree else None, conflict=conflict, structures_s=s_heights,
                             both_out_of_place=both_out, votes=votes, duplicate=bool(verdict)))
    del ras
    torch.cuda.empty_cache()
    # floating: 26-connected pieces of the shape on 64³, apart from the largest
    G = 64
    cv = np.clip(((V + 0.5) * G).astype(int), 0, G - 1)
    occ = np.zeros((G, G, G), bool)
    occ[tuple(cv.T)] = True
    lab3, n3 = ndimage.label(occ, structure=np.ones((3, 3, 3)))
    sizes = ndimage.sum(occ, lab3, range(1, n3 + 1))
    main_ = int(np.argmax(sizes)) + 1
    vlab = lab3[tuple(cv.T)]
    floating = []
    for k in range(1, n3 + 1):
        if k == main_:
            continue
        m = vlab == k
        if m.sum() < 30:
            continue
        ps = np.bincount(vpart[m], minlength=len(labels))
        floating.append(dict(cells=int(sizes[k - 1]), vertices=int(m.sum()), parts={labels[int(p)]['name']: int(ps[p]) for p in np.nonzero(ps)[0]},
                             centre=Vo[m].mean(0).round(3).tolist()))
    rec = dict(stage2=s2, stage3=s3, frame=fr, parts=parts, duplicates=dups, floating=floating, extra=extra,
               main_body_cells=int(sizes[main_ - 1]), pieces=int(n3))
    json.dump(rec, open(os.path.join(out, 'candidates.json'), 'w'), indent=1, ensure_ascii=False)
    print(f'[candidates] parts {len(parts)} (flat {len(names)}); stacked flat pairs {len(dups)}, duplicates '
          f'{sum(d["duplicate"] for d in dups)}; floating pieces {len(floating)} (of {n3}); extra {len(extra)}', flush=True)
    for d_ in dups:
        print(f'  겹친 판 {d_["parts"]} 간격 {d_["gap"]} 법선 거리 {d_["offset"]} 면 겹침 {d_["plane_overlap"]} '
              f'투표 { {k: v["vote"] for k, v in d_["votes"].items()} } 위치 어긋남 둘 다 {d_["both_out_of_place"]} → 중복 {d_["duplicate"]}', flush=True)
    for e_ in extra:
        print(f'  넘침 {e_["part"]} {e_["view"][:13]} 그림 밖 {e_["off_drawing"]}', flush=True)
    for f_ in floating[:8]:
        print(f'  떠 있는 조각 칸 {f_["cells"]} 중심 {f_["centre"]} 부품 {f_["parts"]}', flush=True)


if __name__ == '__main__':
    main()
