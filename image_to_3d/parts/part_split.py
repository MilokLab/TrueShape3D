"""
Stage 2 — parts as labels on the one generated mesh (no separate closed meshes), for stage 3 (relations against the
drawn views) to check and stage 4 to correct with. Each step is a hint the next ones check again, not an answer.

  1 candidates  the views' fused DINOv3 features on the shape stage's 32³ structure cells (generate_mv.py SAVE_FEAT),
                over-segmented on purpose (k-means on features + a little position, many more groups than parts, each
                group split into its 26-connected pieces): part CANDIDATES, never the answer
  2 adjacency   which candidates touch (26-neighbour cells), and how alike their mean features are
  3 evidence    SAM 3 on the drawn views with the part vocabulary (sam3_part_vocab.json, 238 words — every word's
                instances, never one word alone; cached per object, the masks do not depend on the generation seed).
                Dropped: an instance holding (nearly) the whole object, one spilling out of the object, one scattered
                into specks (noise). Kept whatever its size when it is one compact piece — a shuttle's small wheel, a
                biplane's wire joint. Our mesh drawn under each view's fitted camera tells which candidate each pixel
                shows (occlusion: only the visible surface counts)
  4 merge/split adjacent candidates that the same instances cover together merge; a candidate an instance cuts through
                in two or more views splits along it; the features' likeness tips weak evidence
  5 labels      each part named after the word whose instances match it best across the views, unnamed when none does

Pictures s1…s5 under the views' fitted cameras, part_split.json the numbers.
(runtime/envs/main/bin/python)  usage: part_split.py <raw.pt> <feat.npz> <views_fit dir> <out dir> [sam3 cache.npz]
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from image_to_3d.paths import label_font
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
T = 300
R = 512                                                   # raster size of the candidate-id maps
BG = (40, 40, 44)
PAL = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [220, 190, 255],
                [170, 110, 40], [255, 250, 200], [128, 0, 0], [170, 255, 195], [128, 128, 0], [255, 215, 180],
                [0, 0, 128], [128, 128, 128]], np.float32) / 255
OVER = float(os.environ.get('PS_OVER', '25'))             # structure cells per candidate (over-segmentation)
POSW = float(os.environ.get('PS_POSW', '2.0'))            # position's weight against the features in it
WHOLE, SPILL = 0.8, 0.7                                   # instance: ≥ 80 % of the object = whole; < 70 % inside = spill
SPECK = 0.5                                               # largest piece < 50 % of the instance (and ≥ 5 pieces) = specks


def font(n=17):
    return label_font(n)


def colours(lab):
    return PAL[np.asarray(lab) % len(PAL)]


# ---------------------------------------------------------------- 1 candidates

def cell_features(feat_npz, structure32):
    z = np.load(feat_npz)
    F, C = z['feats'].astype(np.float32), z['cells'].astype(np.int64)
    key = lambda c: (c[:, 0] * 32 + c[:, 1]) * 32 + c[:, 2]
    look = dict(zip(key(C).tolist(), range(len(C))))
    s = structure32.astype(np.int64)
    hit = np.array([look.get(k, -1) for k in key(s).tolist()])
    keep = hit >= 0
    f = F[hit[keep]]
    return s[keep], f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)


def kmeans(X, k, seed=0, it=60):
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(X)))]
    d = ((X - X[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        idx.append(int(rng.choice(len(X), p=d / max(d.sum(), 1e-12))))
        d = np.minimum(d, ((X - X[idx[-1]]) ** 2).sum(1))
    c = X[idx]
    for _ in range(it):
        lab = ((X[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        new = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return lab


def candidates(cells, f):
    """Over-segmentation: k-means on PCA-16 features + position (half the features' spread), then every group cut into
    its 26-connected pieces — a candidate is one touching lump of alike cells."""
    X = f - f.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    Y = X @ Vt[:16].T
    p = (cells + 0.5) / 32 - 0.5
    # position weighs as much as POSW × the features' spread: candidates as compact lumps (supervoxels) — at 0.5 they
    # came out as interleaved patches on the shuttle and the parts built from them stayed patchy
    p = (p - p.mean(0)) * np.sqrt(POSW * Y.var(0).sum() / max(p.var(0).sum(), 1e-9))
    k = max(8, int(round(len(cells) / OVER)))
    lab = kmeans(np.hstack([Y, p]).astype(np.float32), k)
    g = np.full((32, 32, 32), -1)
    g[tuple(cells.T)] = lab
    out = np.full(len(cells), -1)
    n = 0
    for j in range(k):
        comp, m = ndimage.label(g == j, structure=np.ones((3, 3, 3)))
        for c in range(1, m + 1):
            sel = comp[tuple(cells.T)] == c
            out[sel] = n
            n += 1
    return out, k


# ---------------------------------------------------------------- 2 adjacency

def adjacency(cells, cand, f):
    g = np.full((34, 34, 34), -1)
    g[tuple((cells + 1).T)] = cand
    pairs = {}
    for d in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
              (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]:
        a = g[1:33, 1:33, 1:33]
        b = g[1 + d[0]:33 + d[0], 1 + d[1]:33 + d[1], 1 + d[2]:33 + d[2]]
        m = (a >= 0) & (b >= 0) & (a != b)
        for x, y in zip(a[m].tolist(), b[m].tolist()):
            k = (min(x, y), max(x, y))
            pairs[k] = pairs.get(k, 0) + 1
    n = cand.max() + 1
    mu = np.stack([f[cand == i].mean(0) for i in range(n)])
    mu /= np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-6)
    return {k: dict(contact=v, alike=float(mu[k[0]] @ mu[k[1]])) for k, v in pairs.items()}, mu


# ---------------------------------------------------------------- 3 evidence

def views_of(views_dir):
    vj = json.load(open(os.path.join(views_dir, 'views.json')))
    meta = json.load(open(os.path.join(views_dir, 'transforms.json')))
    fr = {f['file_path']: np.array(f['transform_matrix']) for f in meta['frames']}
    return [(f, fr[f]) for f in vj['real']], float(meta['camera_angle_x'])


def sam3_instances(views_dir, cache):
    """Every word's instances on every drawn view (grey ground) — packed at R², cached per object (with the words and
    the view rule it was made with: another vocabulary makes it again).
    (11-18 user) Across the views: the first two drawn views (front, side) are asked every word; a later view only
    the words that scored SAM3_VIEW_KEEP (0.05 — a sixth of the 0.3 an instance needs) or more in one of them. On 109
    views of 38 objects' records the five test objects kept 1002 of 1002 instances with 60 % of the queries (0.1: 99.7 %,
    56 %). A part neither of the first two views shows at all is the case it can miss. SAM3_VIEW_KEEP=0: every word on
    every view, as before."""
    words = [w['word'] for w in json.load(open(os.path.join(HERE, 'sam3_part_vocab.json')))['words']]
    keep_at = float(os.environ.get('SAM3_VIEW_KEEP', '0.05'))
    # (11-26 user) and the pictures it read: a job run again with the pictures placed otherwise makes it again
    from image_to_3d.npz_io import pictures_id
    tag = dict(words=words, view_keep=keep_at, pictures=pictures_id(views_dir))
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if 'made' in z and z['made'].item() == tag:
            return z['rec'].item()
        print('[part_split] SAM 3 cache made with other words, another view rule or other pictures — made again', flush=True)
    from image_to_3d.parts.parts import Sam3Parts
    from image_to_3d import tick, acc
    S3 = Sam3Parts()
    tick('part_split SAM 3 model load', key='sam', sync=True)
    rec, best = {}, {}
    for vi, (f, _) in enumerate(views_of(views_dir)[0]):
        a = np.asarray(Image.open(os.path.join(views_dir, f)).convert('RGBA'))
        al = a[..., 3:4].astype(np.float32) / 255
        rgb = (a[..., :3] * al + np.array([200, 200, 200]) * (1 - al)).astype(np.uint8)
        tq = time.time()
        view = S3.view(Image.fromarray(rgb))
        if os.environ.get('TIME_DETAIL') == '1':
            torch.cuda.synchronize()
            acc('sam3 image encoding', time.time() - tq)
        insts = []
        asked = words if vi < 2 or keep_at <= 0 else [w for w in words if best.get(w, 0.0) >= keep_at]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            res = S3.query_many(view, asked)
        if vi < 2:
            for w in asked:
                best[w] = max(best.get(w, 0.0), S3.max_score[w])
        for w, (ms, sc) in zip(asked, res):
            tq = time.time()
            for m, s in zip(ms, sc):
                small = np.asarray(Image.fromarray(m).resize((R, R), Image.NEAREST))
                if small.any():
                    insts.append((w, float(s), np.packbits(small)))
            acc('instances resized to R² and packed', time.time() - tq)
        rec[f] = dict(obj=np.packbits(np.asarray(Image.fromarray(a[..., 3] > 127).resize((R, R), Image.NEAREST))),
                      insts=insts)
        print(f'[part_split] SAM 3 {f}: {len(insts)} instances from {len(asked)} of {len(words)} words', flush=True)
    # done with SAM 3 (fp32, ≈ 3.4 GB): off the GPU before the mesh work (10-15 VRAM: 6.2 GB peak with it resident)
    S3.model.to('cpu')
    del view
    torch.cuda.empty_cache()
    if cache:
        np.savez_compressed(cache, rec=np.array(rec, dtype=object), made=np.array(tag, dtype=object))
    return rec


def judge(m, obj):
    """'keep' | 'whole' | 'spill' | 'specks' — never by size alone."""
    a = int(m.sum())
    inside = int((m & obj).sum())
    if inside >= WHOLE * max(int(obj.sum()), 1):
        return 'whole'
    if inside < SPILL * a:
        return 'spill'
    lab, n = ndimage.label(m)
    if n >= 5 and np.bincount(lab.ravel())[1:].max() < SPECK * a:
        return 'specks'
    return 'keep'


class IdRaster:
    """Our mesh under a view's fitted camera: which triangle each pixel shows (visible surface only)."""

    def __init__(self, V, F):
        from image_to_3d import raster as dr
        self.dr = dr
        self.ctx = dr.RasterizeCudaContext()
        P = torch.tensor(V, dtype=torch.float32, device='cuda')
        self.W = torch.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)    # the generator frame → the cameras' world
        self.F = torch.tensor(F, dtype=torch.int32, device='cuda')

    def tri(self, c2w, fov):
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device='cuda')
        c = self.W @ w2c[:3, :3].T + w2c[:3, 3]
        f = 1.0 / np.tan(fov / 2)
        w = -c[:, 2]
        clip = torch.stack([f * c[:, 0], f * c[:, 1], (w - 2.0) / 3.0 * w, w], 1)[None].contiguous()
        rast, _ = self.dr.rasterize(self.ctx, clip, self.F, (R, R))
        return (rast[0, ..., 3].long() - 1).flip(0).cpu().numpy()         # −1 = background


def project(P, c2w, fov):
    """3D points → pixel (u, v) at R², as the rasteriser."""
    W = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
    w2c = np.linalg.inv(c2w)
    c = W @ w2c[:3, :3].T + w2c[:3, 3]
    f = 1.0 / np.tan(fov / 2)
    x, y = f * c[:, 0] / -c[:, 2], f * c[:, 1] / -c[:, 2]
    return np.stack([(x + 1) / 2 * R, (1 - y) / 2 * R], 1)


# ---------------------------------------------------------------- 4 merge / split, 5 labels

class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main():
    from image_to_3d import tick, acc, acc_report
    tick('part_split start-up (interpreter, imports)')
    raw_pt, feat_npz, views_dir, out = sys.argv[1:5]
    cache = sys.argv[5] if len(sys.argv) > 5 else None
    os.makedirs(out, exist_ok=True)
    tag = os.path.basename(os.path.normpath(out))
    t0 = time.time()
    r = torch.load(raw_pt, weights_only=False)
    V, F = r['vertices'].float().numpy().astype(np.float64), r['faces'].numpy()
    rec = dict(raw=raw_pt, features=feat_npz, views=views_dir)
    tick('part_split load raw.pt')

    # 1 candidates
    cells, f = cell_features(feat_npz, r['structure32'].numpy())
    cand, k = candidates(cells, f)
    n = int(cand.max() + 1)
    rec['candidates'] = dict(cells=int(len(cells)), kmeans_k=k, candidates=n)
    tick('part_split features + over-segmentation (k-means)')
    # every vertex → its structure cell's candidate (a vertex outside the structure: the nearest cell)
    g = np.full((32, 32, 32), -1)
    g[tuple(cells.T)] = np.arange(len(cells))
    vc = g[tuple(np.clip(((V + 0.5) * 32).astype(int), 0, 31).T)]
    if (vc < 0).any():
        vc[vc < 0] = cKDTree((cells + 0.5) / 32 - 0.5).query(V[vc < 0])[1]
    vcand = cand[vc]
    tcand = vcand[F[:, 0]]
    vcand0 = vcand.copy()                               # (for the picture: before any split)

    # 2 adjacency
    adj, mu = adjacency(cells, cand, f)
    alike = np.array([a['alike'] for a in adj.values()])
    rec['adjacency'] = dict(pairs=len(adj), alike_median=round(float(np.median(alike)), 3))

    # 3 evidence
    tick('part_split candidates on the mesh + adjacency')
    t = time.time()
    sam = sam3_instances(views_dir, cache)
    tick('part_split SAM 3 instances (load, encode, 238 words × views — or the cache)', sync=True)
    acc_report('part_split ')
    vlist, fov = views_of(views_dir)
    rast = IdRaster(V, F)
    ev = []                                             # per view: candidate map, kept instances
    drop = {'whole': 0, 'spill': 0, 'specks': 0}
    for fname, c2w in vlist:
        tri = rast.tri(c2w, fov)
        cm = np.where(tri >= 0, tcand[np.maximum(tri, 0)], -1)
        P = np.bincount(cm[cm >= 0], minlength=n)
        obj = np.unpackbits(sam[fname]['obj'])[:R * R].reshape(R, R).astype(bool)
        kept = []
        for w, s, pk in sam[fname]['insts']:
            m = np.unpackbits(pk)[:R * R].reshape(R, R).astype(bool)
            j = judge(m, obj)
            if j != 'keep':
                drop[j] += 1
                continue
            inside = np.bincount(cm[m & (cm >= 0)], minlength=n)
            share = float((m & obj).sum()) / max(int(obj.sum()), 1)
            # weight: SAM 3's score × how specific the instance is — one holding 70 % of the object says little about
            # where a part ends (it voted the shuttle's wings into its body), a wheel or a fin says a lot
            kept.append(dict(word=w, score=s, weight=s * (1 - share), share=share, mask=m,
                             frac=inside / np.maximum(P, 1)))
        ev.append(dict(file=fname, c2w=c2w, cmap=cm, P=P, insts=kept))
    rec['evidence'] = dict(kept=[len(e['insts']) for e in ev], dropped=drop, seconds=round(time.time() - t, 1))
    tick('part_split evidence (mesh raster per view, instance judging)')
    print(f'[part_split] evidence: kept {rec["evidence"]["kept"]} per view, dropped {drop}', flush=True)
    # (10-12) the kept instances themselves — which word took which part of which view — for the review pictures
    np.savez_compressed(os.path.join(out, 'evidence_kept.npz'),
                        view=np.array([e['file'] for e in ev for _ in e['insts']]),
                        word=np.array([i['word'] for e in ev for i in e['insts']]),
                        score=np.array([i['score'] for e in ev for i in e['insts']], np.float32),
                        weight=np.array([i['weight'] for e in ev for i in e['insts']], np.float32),
                        mask=np.array([np.packbits(i['mask']) for e in ev for i in e['insts']]))

    # 4a split: a candidate an instance cuts through (25–75 % of its visible pixels inside) in ≥ 2 views
    cuts = {}
    for vi, e in enumerate(ev):
        for ii, ins in enumerate(e['insts']):
            for c in np.where((ins['frac'] >= 0.25) & (ins['frac'] <= 0.75) & (e['P'] >= 60))[0]:
                cuts.setdefault(int(c), []).append((vi, ii))
    newc = cand.copy()
    nxt = n
    splits = 0
    for c, lst in cuts.items():
        if len({vi for vi, _ in lst}) < 2:
            continue
        # cells of c by which side of each cutting instance their visible pixels fall, summed over the cuts
        sel = np.where(cand == c)[0]
        score = np.zeros(len(sel))
        seen = np.zeros(len(sel))
        pos = {int(x): i for i, x in enumerate(sel)}
        for vi, ii in lst:
            e = ev[vi]
            m = e['insts'][ii]['mask']
            tri = rast.tri(e['c2w'], fov)
            pix = (tri >= 0) & (e['cmap'] == c)
            cl = vc[F[tri[pix], 0]]
            inside = m[pix]
            for cc, ins in zip(cl.tolist(), inside.tolist()):
                i = pos.get(cc)
                if i is not None:
                    score[i] += 1 if ins else -1
                    seen[i] += 1
        a = score > 0
        if seen.any() and 0.15 < a[seen > 0].mean() < 0.85:
            un = seen == 0                                   # unseen cells: the side of their nearest seen cell
            if un.any() and (~un).any():
                a[un] = a[~un][cKDTree(cells[sel][~un]).query(cells[sel][un])[1]]
            newc[sel[a]] = nxt
            nxt += 1
            splits += 1
    if splits:
        _, newc = np.unique(newc, return_inverse=True)
        cand = newc
        n = int(cand.max() + 1)
        vcand = cand[vc]
        tcand = vcand[F[:, 0]]
        adj, mu = adjacency(cells, cand, f)
        for e in ev:
            tri = rast.tri(e['c2w'], fov)
            e['cmap'] = np.where(tri >= 0, tcand[np.maximum(tri, 0)], -1)
            e['P'] = np.bincount(e['cmap'][e['cmap'] >= 0], minlength=n)
            for ins in e['insts']:
                inside = np.bincount(e['cmap'][ins['mask'] & (e['cmap'] >= 0)], minlength=n)
                ins['frac'] = inside / np.maximum(e['P'], 1)

    # 4b merge: per adjacent pair, instances covering both (≥ 50 % of each's visible pixels) vote together, an
    # instance covering one (≥ 50 %) and hardly the other (≤ 10 %, the other seen) votes apart; weighted by SAM 3 score
    # × specificity
    alike = np.array([a['alike'] for a in adj.values()])
    am, asd = float(np.median(alike)), float(alike.std() + 1e-6)
    pair_ev = {}
    for (i, j), a in adj.items():
        tog = apart = 0.0
        for e in ev:
            if e['P'][i] < 20 or e['P'][j] < 20:
                continue
            for ins in e['insts']:
                fi, fj = ins['frac'][i], ins['frac'][j]
                if fi >= 0.5 and fj >= 0.5:
                    tog += ins['weight']
                elif (fi >= 0.5 and fj <= 0.1) or (fj >= 0.5 and fi <= 0.1):
                    apart += ins['weight']
        s = (tog - apart) / (tog + apart + 0.3) + 0.25 * (a['alike'] - am) / asd
        pair_ev[(i, j)] = dict(together=round(tog, 2), apart=round(apart, 2), alike=round(a['alike'], 3), score=round(s, 3))
    # group by group, not pair by pair: one pair over the bar used to chain whole groups together (the shuttle's wings
    # into its body although SAM 3's 'fuselage' held the body without them) — each step the two touching groups with the
    # best summed evidence (all their touching candidate pairs) merge, and the evidence is summed again
    grp = {i: {i} for i in range(n)}

    def gscore(A, B):
        tog = apart = wsum = asum = 0.0
        for i in A:
            for j in B:
                p = pair_ev.get((min(i, j), max(i, j)))
                if p:
                    c = adj[(min(i, j), max(i, j))]['contact']
                    tog += p['together']
                    apart += p['apart']
                    asum += p['alike'] * c
                    wsum += c
        if not wsum:
            return None, 0.0
        return (tog - apart) / (tog + apart + 0.3) + 0.25 * (asum / wsum - am) / asd, apart

    merged = 0
    while True:
        best = None
        keys = list(grp)
        for x in range(len(keys)):
            for y in range(x + 1, len(keys)):
                sc, _ = gscore(grp[keys[x]], grp[keys[y]])
                if sc is not None and sc > 0.15 and (best is None or sc > best[0]):
                    best = (sc, keys[x], keys[y])
        if best is None:
            break
        _, a_, b_ = best
        grp[a_] |= grp.pop(b_)
        merged += 1
    # a group no kept instance speaks for (none covers ≥ 50 % of any of its candidates in a view) joins its most alike
    # touching group when nothing sets the two apart — evidence, not size: a wheel an instance caught stays itself
    spoken = np.zeros(n, bool)
    for e in ev:
        for ins in e['insts']:
            spoken |= (ins['frac'] >= 0.5) & (e['P'] >= 5)
    absorbed = 0
    for g_ in [g for g in list(grp) if not any(spoken[i] for i in grp[g])]:
        if g_ not in grp:
            continue
        cands = []
        for h in grp:
            if h == g_:
                continue
            sc, ap = gscore(grp[g_], grp[h])
            if sc is not None and ap == 0:
                cands.append((sc, h))
        if cands:
            h = max(cands)[1]
            grp[h] |= grp.pop(g_)
            absorbed += 1
    root = np.zeros(n, int)
    for k_, (g, mem) in enumerate(grp.items()):
        root[list(mem)] = k_
    _, part_of = np.unique(root, return_inverse=True)
    parts = part_of[cand]
    npart = int(parts.max() + 1)
    vpart = part_of[vcand]
    pnames = [None] * npart
    rec['merge_split'] = dict(splits=splits, candidates_after_split=n, parts=npart,
                              group_merges=merged, absorbed_unspoken=absorbed)

    # 5 labels: the word whose kept instances match a part best (IoU of the part's visible pixels with the instance)
    names = []
    for p in range(npart):
        best = {}
        for e in ev:
            pm = np.isin(e['cmap'], np.where(part_of == p)[0])
            if pm.sum() < 20:
                continue
            for ins in e['insts']:
                iou = (pm & ins['mask']).sum() / max((pm | ins['mask']).sum(), 1)
                if iou > best.get(ins['word'], (0, 0))[0]:
                    best[ins['word']] = (float(iou), ins['score'])
        w = max(best, key=lambda k: best[k][0] * (0.5 + best[k][1])) if best else None
        nm = pnames[p] or (w if w and best[w][0] >= 0.4 else None)
        names.append(dict(part=p, name=nm, from_sam3=pnames[p] is not None, iou=round(best.get(nm, (0, 0))[0], 3) if nm else 0,
                          cells=int((parts == p).sum())))
    rec['labels'] = names
    rec['seconds'] = round(time.time() - t0, 1)

    tick('part_split merge / split / labels')
    # pictures

    json.dump(rec, open(os.path.join(out, 'part_split.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    # for stage 3 (relations.py): the structure cells, their candidate and part, every vertex's cell, the part names
    np.savez_compressed(os.path.join(out, 'parts.npz'), cells=cells.astype(np.int16), cand=cand.astype(np.int32),
                        part_of=part_of.astype(np.int32), vcell=vc.astype(np.int32),
                        names=np.array([x['name'] or '' for x in names]))
    print(f'[part_split] {rec["candidates"]["candidates"]} candidates → {npart} parts, '
          f'{sum(1 for x in names if x["name"])} named ({rec["seconds"]} s)', flush=True)


if __name__ == '__main__':
    main()
