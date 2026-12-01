"""A generated mesh made into one closed, single-layer surface (runtime/envs/main/bin/python).

usage: solidify.py <in.ply | raw.pt> <out.ply> [grid, default 1024] [thickness in voxels, default 0.75]
env:   MIRROR (1 | 0, default 1): the distance grid's +X half (the side the side view saw) copied onto −X about the
       box's mid-plane — the result symmetric, as blender_fix.py's symmetrize made it

The generator's surfaces come as double skins — two sheets ~0.0002 apart — and open shells. Smoothing and adaptive
remeshing assume one closed surface: on the double skin they push the two sheets through each other (patchy
shading) and wipe thin parts as noise. So the mesh is turned into a solid first:
  1 unsigned distance from the points of a voxel grid over the model's box (GPU BVH) — a voxel within `thickness`
    voxels of the surface is solid: every sheet becomes a slab at least one voxel thick, the two skins one slab
  2 enclosed cavities filled (binary fill holes): a closed hull becomes solid; then (SOLID_ESCAPE, 11-02) the hollows
    the generator left as skins — seeing out along few of the 26 lattice directions, bounded mostly by wall (escape_fill) — a point a drawn view looks at
    directly not counted as one (SOLID_ESCAPE_SEEN, 11-08: a pickup's open bed was filled from its corners); and
    (SOLID_FILL=close, default) the
    inside a closing by SOLID_CLOSE voxels encloses filled too (its bridges not kept — 11-02: they joined separate
    parts; it does not close a hole through a thin skin); filled again after the thicker slab and the diagonal fix
  3 (SOLID_EXTRACT=dc, default since 10-28) dual contouring (dual_contour): the topology from the slab SOLID_LEVEL
    voxels thick, each cell's vertex where the generator's own planes, offset by the thickness, meet — its straight
    edges and corners kept (10-28 user: marching cubes cut each of them across, the generator's fine stair grew to a
    coarse one; the shuttle's closed surface 0.56 → 0.375 voxel from the generator's, p99 1.65 → 0.72)
  3' (SOLID_EXTRACT=mc) the zero level of (distance − thickness), cavities counted as inside, contoured once (marching cubes): the level
    falls between grid points where the offset surface really is — one watertight surface without stair steps.
    Contoured at SOLID_LEVEL voxels (default 1.25; 0 = at the thickness, as before 10-21) and moved back in to the
    thickness along the distance's gradient: under one voxel off the surface the unsigned distance's fold is inside the
    grid edges and the surface came in bands like contour lines (a car's bonnet; neighbour-face angle mean 5.9° → 2.9°)
Axes and scale unchanged.
(The silhouette edit against the pictures, --silhouette, experimental since 10-01 and off, taken out 10-27.)
"""
import json
import os
import sys
import time

import numpy as np
import torch
import trimesh
import cumesh
from image_to_3d.mesh.bvh import BVH
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage import measure


def see_through_patches(V, F, views_dir, depth_dir):
    """(10-29 user: a car's trunk garnish and the shuttle's flanks came out with holes the drawings do not have — steep,
    reflective places the generator's decoder left open while its 32³ structure held them, so stage 4's per-cell
    integration never saw them) per drawn view, the pixels its picture calls the object (eroded 3 px) where our shape
    lets the ray through to the background, of at least SOLID_PATCH_MIN (20) px: the depth the witnesses agree on there
    (depth_dir: ballot_roles.consensus_evidence on this shape, 11-16 — a TripoSplat 3DGS face patch per view before;
    fitted to ours once more by a plane) made a small mesh — each 2×2 block of such
    pixels two triangles — added to the shape before the closing, which then makes it one surface with the rest.
    Two rules keep it a skin's patch (10-29, the crane): a hole's pixels only within its rim's depths ± the tolerance,
    and no block across a depth jump of over SOLID_PATCH_STEP pixel widths. A third (11-17 user: thin plates and
    stair-like pieces on the ship, the pickup, the crane's tracks, the biplane — each a patch held by one of its sides):
    a piece stands only when our surface encloses it — SOLID_PATCH_RIM (0.9) of its outline's pixels meeting our
    surface in 3D (0: one pixel meeting is enough, as before).
    A pit counts as such a hole (12-02, SOLID_PATCH_PIT, default on): a basin of our depth the witnesses' depth does
    not share — the skin open there and walled behind by the closing. Its patch lies at our rim's level, and the
    closing fills what it then encloses.
    → (vertices, faces) to append, record"""
    from image_to_3d.evidence import integrate as I
    from image_to_3d.repair import zoom_check as ZC
    S = I.S
    meta = json.load(open(os.path.join(views_dir, 'transforms.json')))
    frames = {f['file_path']: f for f in meta['frames']}
    fov = float(meta['camera_angle_x'])
    real = json.load(open(os.path.join(views_dir, 'views.json')))['real']
    tol = I.EV_TOL * float((V.max(0) - V.min(0)).max())
    rng = np.random.default_rng(0)
    min_px = int(os.environ.get('SOLID_PATCH_MIN', '20'))
    step = float(os.environ.get('SOLID_PATCH_STEP', '3'))
    rim_min = float(os.environ.get('SOLID_PATCH_RIM', '0.9'))
    pit_on = os.environ.get('SOLID_PATCH_PIT', '1') == '1'     # (12-02) pits too, below; 0: see-through holes only
    # (11-22 user, the biplane: every patch of every view dropped — its head wing a hole in the plan off its rim's
    # depths, its tail fin's cloth cut by the depth jumps of the two fins overlapping in the side) the rules above
    # judge one view alone. A hole pixel they dropped is patched still when another view sees the same point as a gap
    # too — its picture's object where our shape is not — and no view sees it on its background: two views and no
    # veto, the rule of every cut and fill (10-28, 11-20). (11-26 user: always on, its switch of 11-25 removed — and
    # the agreement frees the rim's depths only, see below)
    # (11-03 user: the space plane's tail grew long speckled "wings" behind its trailing edges — the rear view's 3DGS
    # depth there hung the patch out behind the tail, where its rim's depths (the wing, long along that view's rays)
    # did not stop it) a patch is one view's evidence and stands only where the other views do not call the place
    # empty (1:3): each of its points, seen in every other drawn view, must land on the drawing's object or on our own
    # shape there (our shape covers what the fitted cameras leave of the drawings' outlines — no tolerance of its own)
    from image_to_3d.parts.part_split import project as _project, R as _R
    seen, gap = {}, {}
    for g in real:
        alg = np.asarray(Image.open(os.path.join(views_dir, g)).convert('RGBA'))[..., 3]
        pmg = np.asarray(Image.fromarray(alg).resize((S, S), Image.NEAREST)) > 127
        tri_g, _, _ = ZC.render(V, F, np.array(frames[g]['transform_matrix']), fov, S)
        seen[g] = ndimage.binary_dilation(pmg | (tri_g >= 0), iterations=1)
        gap[g] = ndimage.binary_erosion(pmg, iterations=3) & (tri_g < 0)       # (its picture's object, our shape absent)
    PV, PF, rec, base = [], [], {}, 0
    for f in real:
        ev = os.path.join(depth_dir, f[:-4] + '_evidence.npz')
        if not os.path.exists(ev):
            continue
        e = np.load(ev)
        zg, valid = e['depth'].astype(np.float64), e['valid']
        al = np.asarray(Image.open(os.path.join(views_dir, f)).convert('RGBA'))[..., 3]
        pm = np.asarray(Image.fromarray(al).resize((S, S), Image.NEAREST)) > 127
        c2w = np.array(frames[f]['transform_matrix'])
        tri, dep, _ = ZC.render(V, F, c2w, fov, S)
        mv = tri >= 0
        both = valid & mv & pm
        if both.sum() < 200:
            continue
        by, bx = np.nonzero(both)
        p, _ = I.fit_plane(dep[both] - zg[both], np.stack([bx / S - 0.5, by / S - 0.5], 1), tol, rng)
        yy, xx = np.mgrid[:S, :S]
        za = zg + p[0] + p[1] * (xx / S - 0.5) + p[2] * (yy / S - 0.5)
        hole = ndimage.binary_erosion(pm, iterations=3) & ~mv & valid
        pit = np.zeros((S, S), bool)
        if pit_on:
            # (12-02 user: the owl's chest — pits a skin's thickness wide and deep where the drawing is flat; the
            # generator's skin open there, the closing walled the opening's sides and the view looking in kept it from
            # the hollows' filling) a pit is a basin of our depth — further than the rim all round it — that the
            # witnesses do not share: our basin deeper than theirs at that pixel by more than the tolerance (each
            # against its own surroundings, not one depth against the other — the consensus stands off our surface by
            # up to the tolerance, 12-02 first try: patches at its depth met none of our rims and all went). Patched at
            # our rim's level (the basin filled to where it spills) under the same rules below (its rim's depths, a
            # skin all round it, the other views not empty); the closing then fills what the patch encloses
            from skimage.morphology import reconstruction

            def basin(d, m):
                """how far each pixel lies beyond the level its surroundings hold it to (0 off a basin), and that level"""
                far = float(np.nanmax(np.where(m, d, -np.inf))) + 1.0
                im = np.where(m, -d, -far)
                seed = im.copy()
                seed[1:-1, 1:-1] = im.max()
                lvl = -reconstruction(seed, im, method='erosion')
                return np.where(m, d - lvl, 0.0), lvl
            ours, lid = basin(dep, mv)
            theirs, _ = basin(za, valid & pm)
            pit = mv & valid & ndimage.binary_erosion(pm, iterations=3) & (ours - theirs > tol)
            hole |= pit
            # (the patch grows 2 px past a hole to meet our surface: our level there too — on the rim, off any basin,
            # that level is our own depth)
            za = np.where(ndimage.binary_dilation(pit, structure=np.ones((3, 3), bool), iterations=3) & mv, lid, za)
        lab, n = ndimage.label(hole)
        sz = np.bincount(lab.ravel())
        hole &= sz[lab] >= min_px
        hole[lab == 0] = False
        if not hole.any():
            continue
        lab = np.where(hole, lab, 0)
        # (10-29 user: a crane's boom, wheels and lattice let the 3DGS's background and floaters through — patches hung
        # as walls along the view's rays, a third of the object long, and the closing made them solid)
        # a hole in a skin is bridged at the skin's depth: a hole's pixels kept only within its rim's depths (our
        # shape's, the pixels around it) ± the tolerance; a hole with no rim of ours is not a hole in our skin
        near = ndimage.grey_dilation(lab, size=5)
        rim = np.where(mv & ~hole, near, 0)
        ids = np.arange(n + 1)
        lo = np.asarray(ndimage.minimum(dep, rim, ids), np.float64)
        hi = np.asarray(ndimage.maximum(dep, rim, ids), np.float64)
        has = np.bincount(rim.ravel(), minlength=n + 1) > 0
        has[0] = False
        lo, hi = np.where(has, lo - tol, np.inf), np.where(has, hi + tol, -np.inf)
        within = (za >= lo[near]) & (za <= hi[near])
        kept = hole & within
        # the patch a pixel wider than the hole, to meet the shape's own surface
        grow = ndimage.binary_dilation(kept, iterations=2)
        # (12-02, a pit: grown by the square — the cross leaves a band one pixel wide along a staircase rim, its 2×2
        # blocks broken off the patch, whose outline then lies on the pit itself: not enclosed, dropped)
        grow |= ndimage.binary_dilation(kept & pit, structure=np.ones((3, 3), bool), iterations=2)
        grow &= valid & within
        gy_, gx_ = np.nonzero(grow)
        Pg = I.backproject(gx_.astype(float), gy_.astype(float), za[gy_, gx_], c2w, fov)
        ok = np.ones(len(gy_), bool)
        for g in real:
            if g == f:
                continue
            uv = _project(Pg, np.array(frames[g]['transform_matrix']), fov) * (S / _R)
            u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
            inside = (u >= 0) & (u < S) & (v >= 0) & (v < S)
            ok &= inside & seen[g][np.clip(v, 0, S - 1), np.clip(u, 0, S - 1)]
        grow[gy_[~ok], gx_[~ok]] = False
        idx = -np.ones((S, S), int)
        vv, uu = np.nonzero(grow)
        idx[vv, uu] = np.arange(len(vv))
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
        q = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
        # a depth jump is not a surface: a 2×2 block joined only where each of its four sides steps in depth by at most
        # SOLID_PATCH_STEP (3) pixel widths at that depth (a slope up to ~72° to the view)
        with np.errstate(invalid='ignore'):
            fpx = step * 2 * np.tan(fov / 2) / S * za
            za_, fp = za[:-1, :-1], fpx[:-1, :-1]
            zb, zc, zd = za[:-1, 1:], za[1:, :-1], za[1:, 1:]
            smooth = ((np.abs(za_ - zb) <= fp) & (np.abs(za_ - zc) <= fp) & (np.abs(zb - zd) <= fp)
                      & (np.abs(zc - zd) <= fp))
            # (10-29 user: on the crane, patches between the boom and the body — a rim of both depths — floated free of
            # either, 47 loose pieces after the closing) a patch is a skin's only where it meets our surface in 3D: a
            # piece of it kept only when one of its pixels over our shape lies within that same step of our depth
            touch = grow & mv & (np.abs(za - dep) <= fpx)
        k = q & smooth
        Fv = np.concatenate([np.stack([a[k], c[k], b[k]], 1), np.stack([b[k], c[k], d[k]], 1)])
        nvx = len(vv)
        g = coo_matrix((np.ones(2 * len(Fv)), (np.r_[Fv[:, 0], Fv[:, 1]], np.r_[Fv[:, 1], Fv[:, 2]])), shape=(nvx, nvx))
        ncomp, comp = connected_components(g, directed=False)
        meets = np.zeros(ncomp, bool)
        meets[comp[touch[vv, uu]]] = True
        # (11-17) a hole in a skin has the skin all round it: the piece's outline (its pixels with a neighbour outside
        # it) lies over our surface at our depth. A piece held by one side — a plate hung from an edge, between two
        # parts, a stair down a flank — has most of its outline in the open
        cimg = -np.ones((S + 2, S + 2), int)
        cimg[vv + 1, uu + 1] = comp
        ci = cimg[1:-1, 1:-1]
        edge = np.zeros((S, S), bool)
        for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
            edge |= (ci >= 0) & (cimg[dy:dy + S, dx:dx + S] != ci)
        n_edge = np.bincount(ci[edge], minlength=ncomp)
        n_meet = np.bincount(ci[edge & touch], minlength=ncomp)
        enclosed = n_meet >= rim_min * np.maximum(n_edge, 1)
        open_rim = meets & ~enclosed
        meets &= enclosed
        Fv = Fv[meets[comp[Fv[:, 0]]]]
        used = np.unique(Fv)
        remap = -np.ones(nvx, int)
        remap[used] = np.arange(len(used)) + base
        PV.append(I.backproject(uu[used].astype(float), vv[used].astype(float), za[vv[used], uu[used]], c2w, fov))
        PF.append(remap[Fv])
        base += len(used)
        agreed, agree_rec = 0, dict(all=0, kept=0, floating=0, small=0, one_side=0)
        if len(real) > 1:
            done = np.zeros((S, S), bool)
            done[vv[used], uu[used]] = True
            # (11-26 user, the 30-run test: a plate hung from the RC's rod, loose plates on the biplane's wings) the two
            # views' agreement frees a dropped hole of its rim's depths only — what the biplane's head wing lacked
            # (11-22). A piece still meets our surface in 3D, is SOLID_PATCH_MIN px or more, and is held by our surface
            # on two sides or more of its outline, or enclosed as a one-view patch is (a bridge between the boom and
            # the tail holds at both ends; a flag hung from a rod by one edge does not)
            cand = ndimage.binary_dilation(hole & ~done, iterations=2) & valid & np.isfinite(za) & ~done
            cy, cx = np.nonzero(cand)
            if len(cy):
                Pc = I.backproject(cx.astype(float), cy.astype(float), za[cy, cx], c2w, fov)
                veto = np.zeros(len(cy), bool)
                agree = np.zeros(len(cy), bool)
                for g in real:
                    if g == f:
                        continue
                    uv = _project(Pc, np.array(frames[g]['transform_matrix']), fov) * (S / _R)
                    u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
                    inside = (u >= 0) & (u < S) & (v >= 0) & (v < S)
                    uc, vc = np.clip(u, 0, S - 1), np.clip(v, 0, S - 1)
                    veto |= ~(inside & seen[g][vc, uc])
                    agree |= inside & gap[g][vc, uc]
                # a hole pixel needs another view's gap; the 2 px grown over our shape (to meet it) no view's empty only
                res = np.zeros((S, S), bool)
                keep = ~veto & (agree | ~hole[cy, cx])
                res[cy[keep], cx[keep]] = True
                idx2 = -np.ones((S, S), int)
                ry, rx = np.nonzero(res)
                idx2[ry, rx] = np.arange(len(ry))
                a2, b2, c2, d2 = idx2[:-1, :-1], idx2[:-1, 1:], idx2[1:, :-1], idx2[1:, 1:]
                k2 = (a2 >= 0) & (b2 >= 0) & (c2 >= 0) & (d2 >= 0) & smooth     # (no block across a depth jump, as above)
                if k2.any():
                    F2 = np.concatenate([np.stack([a2[k2], c2[k2], b2[k2]], 1), np.stack([b2[k2], c2[k2], d2[k2]], 1)])
                    n2 = len(ry)
                    g2_ = coo_matrix((np.ones(2 * len(F2)), (np.r_[F2[:, 0], F2[:, 1]], np.r_[F2[:, 1], F2[:, 2]])),
                                     shape=(n2, n2))
                    nc2, comp2 = connected_components(g2_, directed=False)
                    inF = np.zeros(n2, bool)
                    inF[np.unique(F2)] = True
                    cim = -np.ones((S + 2, S + 2), int)
                    cim[ry[inF] + 1, rx[inF] + 1] = comp2[inF]
                    ci2 = cim[1:-1, 1:-1]
                    edge2 = np.zeros((S, S), bool)
                    for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
                        edge2 |= (ci2 >= 0) & (cim[dy:dy + S, dx:dx + S] != ci2)
                    touch2 = (ci2 >= 0) & mv & (np.abs(za - dep) <= fpx)
                    size = np.bincount(ci2[ci2 >= 0], minlength=nc2)
                    meets2 = np.bincount(ci2[touch2], minlength=nc2) > 0
                    n_edge2 = np.bincount(ci2[edge2], minlength=nc2)
                    n_meet2 = np.bincount(ci2[edge2 & touch2], minlength=nc2)
                    enclosed2 = n_meet2 >= rim_min * np.maximum(n_edge2, 1)
                    # the sides it is held on: the runs (8-connected) of its outline that meet our surface
                    runs, _ = ndimage.label(edge2 & touch2, structure=np.ones((3, 3), int))
                    pair = np.unique(np.stack([ci2[runs > 0], runs[runs > 0]], 1), axis=0)
                    sides = np.bincount(pair[:, 0], minlength=nc2) if len(pair) else np.zeros(nc2, int)
                    good = meets2 & (size >= min_px) & ((sides >= 2) | enclosed2)
                    present = np.unique(comp2[inF])
                    agree_rec = dict(all=int(len(present)), kept=int(good[present].sum()), floating=int((~meets2[present]).sum()),
                                     small=int((meets2[present] & (size[present] < min_px)).sum()),
                                     one_side=int((meets2[present] & (size[present] >= min_px) & (sides[present] < 2)
                                                   & ~enclosed2[present]).sum()))
                    F2 = F2[good[comp2[F2[:, 0]]]]
                    if len(F2):
                        u2 = np.unique(F2)
                        rm2 = -np.ones(n2, int)
                        rm2[u2] = np.arange(len(u2)) + base
                        PV.append(I.backproject(rx[u2].astype(float), ry[u2].astype(float), za[ry[u2], rx[u2]], c2w, fov))
                        PF.append(rm2[F2])
                        base += len(u2)
                        agreed = int(len(u2))
        pieces = np.unique(comp[np.unique(np.concatenate([a[k], b[k], c[k], d[k]]))]) if k.any() else np.zeros(0, int)
        rec[f] = dict(holes=int(n), pixels=int(kept.sum()), pit_pixels=int((kept & mv).sum()), off_rim=int((hole & ~within).sum()),
                      cut_blocks=int((q & ~smooth).sum()), pieces=int(len(pieces)),
                      floating_dropped=int((~meets[pieces] & ~open_rim[pieces]).sum()),
                      open_rim_dropped=int(open_rim[pieces].sum()), other_views_empty=int((~ok).sum()),
                      two_views_agree=agreed, two_views_agree_pieces=agree_rec)
    if not PV:
        return np.zeros((0, 3)), np.zeros((0, 3), int), rec
    return np.concatenate(PV), np.concatenate(PF), rec


def fill_holes(g):
    """ndimage.binary_fill_holes(g), the same points: the empty points 6-connected to the grid's border stay empty,
    every other point is inside — found by labelling the empty points once (11-17: scipy's iterated dilation took
    70 s of the biplane's 240 s over its 5 calls, at 1055 × 375 × 832)."""
    lab, n = ndimage.label(~np.asarray(g, bool))          # (the default structure: the 6-connected cross, as scipy's)
    if n == 0:
        return np.ones(lab.shape, bool)
    out_ = np.zeros(n + 1, bool)
    for ax in range(3):
        for s_ in (0, -1):
            out_[np.unique(np.take(lab, s_, axis=ax))] = True
    out_[0] = False
    return ~out_[lab]


def well_composed(g):
    """(well_composed_np on the GPU when the grid fits in its free memory — the same points, 11-17: 62 s of the
    biplane's 240 s on the CPU)"""
    import torch
    n_ = int(np.prod(g.shape))
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * n_:
        return well_composed_np(g)
    gt = torch.from_numpy(np.ascontiguousarray(g, dtype=bool)).cuda()
    S = gt.shape
    added = 0
    for _ in range(64):
        fix = torch.zeros_like(gt)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            sl = lambda i, j: tuple(slice(i, S[k] - 1 + i) if k == a else slice(j, S[k] - 1 + j) if k == b
                                    else slice(None) for k in range(3))
            p00, p10, p01, p11 = gt[sl(0, 0)], gt[sl(1, 0)], gt[sl(0, 1)], gt[sl(1, 1)]
            fix[sl(1, 0)] |= p00 & p11 & ~p10 & ~p01
            fix[sl(0, 0)] |= p10 & p01 & ~p00 & ~p11
        c = {(i, j, k): gt[i:S[0] - 1 + i, j:S[1] - 1 + j, k:S[2] - 1 + k]
             for i in (0, 1) for j in (0, 1) for k in (0, 1)}
        n_in = sum(v.to(torch.uint8) for v in c.values())
        for (i, j, k) in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
            o = (1 - i, 1 - j, 1 - k)
            two_in = (n_in == 2) & c[(i, j, k)] & c[o]
            two_out = (n_in == 6) & ~c[(i, j, k)] & ~c[o]
            t = (1 - i, j, k)
            fix[t[0]:S[0] - 1 + t[0], t[1]:S[1] - 1 + t[1], t[2]:S[2] - 1 + t[2]] |= two_in
            fix[i:S[0] - 1 + i, j:S[1] - 1 + j, k:S[2] - 1 + k] |= two_out
            del two_in, two_out
        del n_in, c
        fix &= ~gt
        k_ = int(fix.sum())
        if not k_:
            break
        gt |= fix
        added += k_
        del fix
    out = gt.cpu().numpy()
    del gt
    torch.cuda.empty_cache()
    return out, added


def well_composed_np(g):
    """Inside grid points added until no two of one kind meet only across a square's diagonal or a cube's (Latecki's
    critical configurations; 11-01 user: no asset passed a mesh check — the wrecking ball's closed surface had 229
    non-manifold edges, every one at such a place). Dual contouring lays one vertex per cell: where two sheets touch
    only across a cell's corner or edge, that vertex or edge is theirs both. Points are only added (the solid joined
    across the touch, a voxel at most), so it ends. → (g, points added)"""
    g = g.copy()
    added = 0
    for _ in range(64):
        fix = np.zeros_like(g)
        # a square's diagonal (inside on one, outside on the other: one configuration for both kinds)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            sl = lambda i, j: tuple(slice(i, g.shape[k] - 1 + i) if k == a else slice(j, g.shape[k] - 1 + j) if k == b
                                    else slice(None) for k in range(3))
            p00, p10, p01, p11 = g[sl(0, 0)], g[sl(1, 0)], g[sl(0, 1)], g[sl(1, 1)]
            fix[sl(1, 0)] |= p00 & p11 & ~p10 & ~p01
            fix[sl(0, 0)] |= p10 & p01 & ~p00 & ~p11
        # a cube's diagonal: two opposite corners of one kind, the six others of the other
        c = {(i, j, k): g[i:g.shape[0] - 1 + i, j:g.shape[1] - 1 + j, k:g.shape[2] - 1 + k]
             for i in (0, 1) for j in (0, 1) for k in (0, 1)}
        n_in = sum(v.astype(np.uint8) for v in c.values())
        for (i, j, k) in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
            o = (1 - i, 1 - j, 1 - k)
            two_in = (n_in == 2) & c[(i, j, k)] & c[o]
            two_out = (n_in == 6) & ~c[(i, j, k)] & ~c[o]
            t = (1 - i, j, k)                    # a corner next to the first, joined to it
            fix[t[0]:g.shape[0] - 1 + t[0], t[1]:g.shape[1] - 1 + t[1], t[2]:g.shape[2] - 1 + t[2]] |= two_in
            fix[i:g.shape[0] - 1 + i, j:g.shape[1] - 1 + j, k:g.shape[2] - 1 + k] |= two_out
        fix &= ~g
        n = int(fix.sum())
        if not n:
            break
        g |= fix
        added += n
    return g, added


def escape_share(g):
    """Per grid point: the share of the 26 lattice directions along which a straight line reaches the grid's border
    through empty points only (an occupied point blocks — itself too). One sweep per direction, slice by slice along its
    leading axis: a point escapes when it is empty and the next point along the direction escapes (past the border: out).
    → float32 [same shape] 0…1 (GPU when there is one)."""
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    emp = torch.from_numpy(~np.asarray(g, bool)).to(dev)
    cnt = torch.zeros(emp.shape, dtype=torch.uint8, device=dev)
    dirs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
    for d in dirs:
        ax = next(i for i in range(3) if d[i])
        oth = [d[i] for i in range(3) if i != ax]
        e = emp.movedim(ax, 0)
        esc = torch.empty_like(e)
        n = e.shape[0]
        prev = None
        for i in (range(n - 1, -1, -1) if d[ax] > 0 else range(n)):
            if prev is None:
                esc[i] = e[i]
            else:
                pp = torch.nn.functional.pad(prev[None, None].to(torch.uint8), (1, 1, 1, 1), value=1)[0, 0].bool()
                esc[i] = e[i] & pp[1 + oth[0]:1 + oth[0] + e.shape[1], 1 + oth[1]:1 + oth[1] + e.shape[2]]
            prev = esc[i]
        cnt += esc.movedim(0, ax).to(torch.uint8)
        del esc
    out = (cnt.float() / len(dirs)).cpu().numpy()
    del emp, cnt
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return out


def hollow_ratio(g, es, see):
    """The hollows (connected empty points seeing out along under `see` of the 26 directions) and, per hollow, the share
    of its boundary faces that are open (an empty point outside it, or the grid's border) rather than wall (a solid
    point). → (labels int32 [shape], open share per label [n + 1], points per label [n + 1])"""
    cand = ~g & (es < see)
    lab, n = ndimage.label(cand)
    del cand
    wall = np.zeros(n + 1)
    opn = np.zeros(n + 1)
    # each pair of neighbours along an axis read once, both ways (11-17: the same counts as rolling the whole grid six
    # times, 15 → ~5 s on the biplane); past the grid's border: open
    for ax in range(3):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        a_, b_, ga, gb = lab[tuple(lo)], lab[tuple(hi)], g[tuple(lo)], g[tuple(hi)]
        for p_, q_, gq in ((a_, b_, gb), (b_, a_, ga)):
            m = p_ > 0
            wall += np.bincount(p_[m & gq], minlength=n + 1)
            opn += np.bincount(p_[m & ~gq & (q_ != p_)], minlength=n + 1)
            del m
        for s_ in (0, -1):
            e = np.take(lab, s_, axis=ax)
            opn += np.bincount(e[e > 0], minlength=n + 1)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    return lab, opn / np.maximum(opn + wall, 1), size


def seen_by_views(g, es, see, lo, h, views_dir):
    """(11-08 user, default; SOLID_ESCAPE_SEEN=0: off) the hollow candidates (empty, seeing out along under `see` of
    the 26 directions) that a drawn view looks at directly — in front of the solid grid's surface at that pixel by more
    than two voxels, or with no surface there. Such a point is open space the picture shows (a pickup's bed seen by the
    top view: its corners and edges see out along few lattice directions, were grouped as a hollow mostly walled and
    filled — wedges rising from the corners, the bed's shape lost). A space no view looks into (a body's inside) stays
    a candidate. Tried on 7 runs (pickup ×3, owl, crane, ship, biplane): the bed's wedges gone, the pickup's front
    wheel clutter and the owl's feet / under-wing clutter much reduced, crane, ship and biplane alike; faces +0–9 %.
    → bool [shape] of the candidates seen"""
    meta = json.load(open(os.path.join(views_dir, 'transforms.json')))
    frames = {f['file_path']: f for f in meta['frames']}
    fov = float(meta['camera_angle_x'])
    real = json.load(open(os.path.join(views_dir, 'views.json')))['real']
    S = int(os.environ.get('SOLID_SEEN_PX', '1024'))
    cand = ~g & (es < see)
    idx = np.argwhere(cand)
    seen = np.zeros(len(idx), bool)
    per = {}
    dev = 'cuda'
    P = torch.tensor(idx, dtype=torch.float32, device=dev) * h + torch.tensor(lo, dtype=torch.float32, device=dev)
    W = torch.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
    Wm = None
    if os.environ.get('SOLID_SEEN_MIRROR', '0') == '1':
        # (11-12 test; 11-16: make_asset.py turns it on when the drawings themselves are mirror symmetric — the views
        # that show the width agreeing, cameras.py symmetry) one side view only: the side it looks at keeps its wheel
        # arches open, the other side — seen by no drawing — had them filled (wheels stuck to the body). A point also
        # counts as seen when its mirror image across the object's mid-plane is
        occ_x = np.nonzero(g.any(axis=(1, 2)))[0]
        cx = lo[0] + (occ_x.min() + occ_x.max()) / 2 * h
        Pm = P.clone()
        Pm[:, 0] = 2 * cx - Pm[:, 0]
        Wm = torch.stack([Pm[:, 0], -Pm[:, 2], Pm[:, 1]], 1)
        del Pm
    del P
    f_ = 1.0 / np.tan(fov / 2)
    # the occluder is the solid grid itself (its slab and closing), not the generator's mesh: the mesh's small gaps let
    # a view "see" into a closed body (11-08 first try: an owl's whole inside counted as open, 2.5× the faces); the
    # grid's surface points z-buffered, each splatted over 3×3 pixels so the lattice leaves no gaps
    sidx = np.argwhere(g & ~ndimage.binary_erosion(g))
    Ws = torch.tensor(sidx, dtype=torch.float32, device=dev) * h + torch.tensor(lo, dtype=torch.float32, device=dev)
    Ws = torch.stack([Ws[:, 0], -Ws[:, 2], Ws[:, 1]], 1)
    for name in real:
        c2w = np.array(frames[name]['transform_matrix'])
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)
        s_v = torch.zeros(len(idx), dtype=torch.bool, device=dev)
        cs = Ws @ w2c[:3, :3].T + w2c[:3, 3]
        zs = -cs[:, 2]
        us = ((f_ * cs[:, 0] / zs + 1) / 2 * S).floor().long()
        vs = ((1 - f_ * cs[:, 1] / zs) / 2 * S).floor().long()
        dep_t = torch.full((S * S,), float('inf'), device=dev)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                uu, vv = us + dx, vs + dy
                ok_ = (zs > 0) & (uu >= 0) & (uu < S) & (vv >= 0) & (vv < S)
                dep_t.scatter_reduce_(0, (vv * S + uu)[ok_], zs[ok_], 'amin')
        dep_t = dep_t.reshape(S, S)
        del cs, zs, us, vs
        for WW in ([W] if Wm is None else [W, Wm]):
            for a in range(0, len(idx), 1 << 22):
                c = WW[a:a + (1 << 22)] @ w2c[:3, :3].T + w2c[:3, 3]
                z = -c[:, 2]
                u = ((f_ * c[:, 0] / z + 1) / 2 * S).floor().long()
                v = ((1 - f_ * c[:, 1] / z) / 2 * S).floor().long()
                ok = (z > 0) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
                d_s = dep_t[v.clamp(0, S - 1), u.clamp(0, S - 1)]
                s_v[a:a + (1 << 22)] |= ok & (z < d_s - 2 * h)
        s_np = s_v.cpu().numpy()
        per[name] = int(s_np.sum())
        seen |= s_np
        del dep_t, s_v, w2c
    del W, Ws, Wm
    torch.cuda.empty_cache()
    out = np.zeros(g.shape, bool)
    out[tuple(idx[seen].T)] = True
    # (11-16) the candidates lying against the seen space with no wall between: seen too. The test above leaves the two
    # voxels in front of a surface unseen (its margin against the z-buffer's own error), and the surface's 3×3 splat
    # another one and a half beside a wall's edge — a layer of candidates along every floor and wall the picture
    # looks at. Joined to a hollow that is filled it was filled with it: a skin over the pickup's bed floor and walls,
    # ending in a step where the open middle (no candidate) begins — 64 % of the fill's exposed boundary on the pickup
    # touched the seen space, 69 % of that under 4 voxels thick. SOLID_SEEN_GROW voxels (3; 0: as before), through
    # candidates only — never through the solid
    grow = int(os.environ.get('SOLID_SEEN_GROW', '3'))
    n_grow = 0
    if grow > 0 and seen.any():
        out2 = ndimage.binary_dilation(out, iterations=grow, mask=cand)
        n_grow = int(out2.sum()) - int(out.sum())
        out = out2
    print(f'[solidify] hollow candidates a drawn view sees directly: {int(seen.sum()):,} of {len(idx):,} '
          f'(per view {per}), +{n_grow:,} lying against them — treated as open', flush=True)
    return out


def escape_fill(g, see=None, open_max=None, views=None):
    """(11-02 user) The hollows the generator left as skins filled — the iron ball's inside (a gap 0.075 × 0.038 of its
    size at the top joined it to the outside, too wide for the closing above; the master was a closed skin 0.16 % of the
    size thick, volume 0.0017 where the solid ball of its radius is ~0.065), a box boom open at one end, a cab through
    its windows, a hollow tyre. The user's call: a game or physics asset is solid there; a thin pipe filled matters to
    a high-precision simulation only, and a pipe that is the object itself is wide open.
      hollow  connected empty points that see out along under SOLID_ESCAPE (0.2) of the 26 lattice directions
      filled  when under SOLID_OPEN (0.21) of its boundary faces are open (an empty point outside it) rather than wall
    Synthetic grids (11-02, open share at 0.2): the ball with its gap 0.002, a deep narrow bore 0.05, a box boom open at
    one end 0.076, a hollow tyre 0.14, a pipe r 20 × 180 open at both ends 0.161, a cab with four windows 0.194 — filled;
    a mug 0.237 (the nearest kept: the margin is the cab's 0.194), a cup 0.354, a pipe r 40 × 120 0.444, a truck's bed
    0.453 — kept; a lattice boom and two plates 8 apart have no hollow. SOLID_ESCAPE=0: off. → (g, points filled, see)"""
    see = float(os.environ.get('SOLID_ESCAPE', '0.2')) if see is None else see
    open_max = float(os.environ.get('SOLID_OPEN', '0.21')) if open_max is None else open_max
    if see <= 0:
        return g, 0, see
    es = escape_share(g)
    if views is not None:
        # (SOLID_ESCAPE_SEEN, default) the points a drawn view sees directly count as seeing out: not a hollow's
        es[seen_by_views(g, es, see, *views)] = 1.0
    lab, ratio, size = hollow_ratio(g, es, see)
    big = np.argsort(-size[1:])[:6] + 1
    print('[solidify] the largest hollows (points, open share): '
          + ', '.join(f'{int(size[k]):,} {ratio[k]:.3f}' for k in big if size[k]), flush=True)
    fill = np.nonzero(ratio < open_max)[0]
    fill = fill[fill > 0]
    if not len(fill):
        return g, 0, see
    g2 = fill_holes(g | np.isin(lab, fill))
    return g2, int((g2 & ~g).sum()), see


def unshown_pieces(V, F, views_dir):
    """(11-17 user: a line and a scrap in the air beside the crane, dashes over the biplane's wing — pieces the
    generator's shape already held loose, kept through the closing, QEM and the finish) the closed surface's pieces
    that do not join its largest one, each asked of every drawn view. A view speaks only on the pixels where it sees
    the piece alone — the piece first on the ray (or nothing: thinner than a pixel) and no other piece of the shape
    on the pixel. Where the piece lies over the rest of the shape the drawing cannot tell it apart and the view
    abstains there (10-28 user: a view abstains only where it sees the piece over our shape). Of the pixels it sees
    alone, over half on its drawing's object (a pixel's margin, as the patches' rule) → 'there', else 'empty'. A piece
    goes when two views say 'empty' and none says 'there' — the same condition as every cut (10-28 user); a piece no
    view can judge stays.
    (11-19 user: the wheels of a small car, a muscle car, an SUV and a grab truck gone, every seed whose wheels came
    loose from the body. The rule of 11-17 — gone unless some view says 'there', a view speaking only when over half
    the piece is seen alone — read silence as absence: a wheel lies over the far wheel from the side, over the other
    axle's wheel and the body from the front and the back, under the body from above, so no view spoke and every
    loose wheel went, 11–16 % of the surface's area. The 11-17 try before it — the same two-views rule with that
    over-half bar — took 1 of 50 pieces; the bar is gone here, a view judges on whatever it sees alone.)
    No size: a loose part the drawings show (a biplane's wire, a wheel) stays. SOLID_LOOSE=0: off.
    → (faces kept [bool], record)"""
    from image_to_3d.repair import zoom_check as ZC
    from image_to_3d.parts.part_split import project as _project, R as _R
    n, comp = connected_components(coo_matrix((np.ones(2 * len(F)), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])),
                                              shape=(len(V), len(V))), directed=False)
    keep = np.ones(len(F), bool)
    if n < 2:
        return keep, dict(pieces=1, loose=0, removed=0)
    fc = comp[F[:, 0]]
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = np.bincount(fc, weights=np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1), minlength=n)
    main = int(np.argmax(area))
    loose = np.setdiff1d(np.unique(fc), [main])
    S = 512
    meta = json.load(open(os.path.join(views_dir, 'transforms.json')))
    frames = {f['file_path']: f for f in meta['frames']}
    fov = float(meta['camera_angle_x'])
    real = json.load(open(os.path.join(views_dir, 'views.json')))['real']
    there, empty = np.zeros(n, int), np.zeros(n, int)
    for g in real:
        c2w = np.array(frames[g]['transform_matrix'])
        al = np.asarray(Image.open(os.path.join(views_dir, g)).convert('RGBA'))[..., 3]
        pm = ndimage.binary_dilation(np.asarray(Image.fromarray(al).resize((S, S), Image.NEAREST)) > 127, iterations=1)
        tri, _, _ = ZC.render(V, F, c2w, fov, S)
        first = np.where(tri >= 0, fc[np.maximum(tri, 0)], -1)             # the piece each pixel's ray meets first
        uv = _project(V, c2w, fov) * (S / _R)
        u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
        inside = (u >= 0) & (u < S) & (v >= 0) & (v < S)
        for j in loose:
            m = (comp == j) & inside
            if not m.any():
                continue
            px = np.unique(v[m] * S + u[m])
            # alone: the ray meets this piece first, or nothing (a piece thinner than a pixel), and no other piece
            # of the shape lies on the pixel — the rest of the shape drawn without it
            fj = first.ravel()[px]
            alone = (fj == j) | (fj < 0)
            if alone.any():
                others = np.zeros(S * S, bool)
                o = inside & (comp != j)
                others[v[o] * S + u[o]] = True
                alone &= ~others[px]
            if not alone.any():
                continue                                                   # (nowhere seen alone: this view abstains)
            if pm.ravel()[px[alone]].sum() * 2 > alone.sum():
                there[j] += 1
            else:
                empty[j] += 1
    gone = [int(j) for j in loose if empty[j] >= 2 and there[j] == 0]
    keep = ~np.isin(fc, gone)
    return keep, dict(pieces=int(n), loose=int(len(loose)), removed=len(gone),
                      unjudged=int(sum(1 for j in loose if empty[j] + there[j] == 0)),
                      removed_area_share=round(float(area[gone].sum() / area.sum()), 5) if gone else 0.0)


DC_HELD = {}                  # (the last dual_contour's vertices held in their cells, at their centres; faces still crossing)


def dual_contour(inside, dist, lo, h, th, bvh, lv=None):
    """The solid's boundary by dual contouring (Ju et al. 2002; 10-28 user: marching cubes cut every edge of the
    generator's corners — its fine stair became a coarse one — where the generator's own dual grid kept them):
      edges      every grid edge whose two ends differ inside / outside crosses the surface once: where the unsigned
                 distance reaches the slab's half-thickness along it (linear between the ends; the middle where
                 the skin's gaps were bridged), its normal the way from the generator's nearest surface point to it
      vertices   one per cell the surface crosses, at the point nearest every crossing's plane (the QEF of its edges'
                 crossings and normals, held a little toward their mean so a flat cell stays put), kept inside its
                 cell — a straight edge or a corner of the generator lands on it, not cut across
      faces      per crossing edge, the quad of the four cells around it, split along its shorter diagonal, turned to
                 face outward
    inside bool [nx, ny, nz] at the grid points, dist their unsigned distance → trimesh (the generator's frame)."""
    lam = float(os.environ.get('SOLID_DC_LAMBDA', '0.05'))
    dims = np.array(inside.shape)
    cells = dims - 1
    cid = lambda i, j, k: (i * cells[1] + j) * cells[2] + k
    P, C = [], []                               # crossings, their four cells
    flip, FREE = [], []
    # (11-12 test; 11-16 default, SOLID_DC_FREE=σ voxels 1.5; 0 = off) an edge both of whose ends lie farther than SOLID_DC_FREE_AT voxels
    # from the generator's surface crosses a boundary the filling made (the escape fill's: a pickup's wheel arches),
    # with no generator plane near it — its nearest one is some other surface, its normal points anywhere, the QEF's
    # vertices came out as a coarse jagged stair. There the crossing and its normal come from the filled grid itself,
    # blurred over σ voxels (its 0.5 level), a smooth boundary; edges near the generator are as before
    fs = float(os.environ.get('SOLID_DC_FREE', '1.5'))
    far_at = (max(lv or th, th) + float(os.environ.get('SOLID_DC_FREE_AT', '1.0'))) * h
    S = ndimage.gaussian_filter(inside.astype(np.float32), fs) if fs > 0 else None
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax], b[ax] = slice(0, -1), slice(1, None)
        ch = inside[tuple(a)] != inside[tuple(b)]
        idx = np.argwhere(ch)                   # the lower end's grid index
        # the four cells around the edge: the edge's own index along ax, the two others less 0 / 1
        o1, o2 = [d for d in range(3) if d != ax]
        ok = (idx[:, o1] >= 1) & (idx[:, o2] >= 1) & (idx[:, o1] < cells[o1]) & (idx[:, o2] < cells[o2])
        idx = idx[ok]
        hi = idx.copy()
        hi[:, ax] += 1
        d0 = dist[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float64)
        d1 = dist[hi[:, 0], hi[:, 1], hi[:, 2]].astype(np.float64)
        in0 = inside[idx[:, 0], idx[:, 1], idx[:, 2]]
        din, dout = np.where(in0, d0, d1), np.where(in0, d1, d0)
        t = np.where(dout > din + 1e-12, ((lv or th) * h - din) / np.maximum(dout - din, 1e-12), 0.5)
        t = np.clip(t, 0.0, 1.0)
        t = np.where(in0, t, 1.0 - t)           # from the lower end
        free = np.zeros(len(idx), bool)
        if S is not None:
            free = np.minimum(d0, d1) > far_at
            s0 = S[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float64)
            s1 = S[hi[:, 0], hi[:, 1], hi[:, 2]].astype(np.float64)
            ts = np.where(np.abs(s0 - s1) > 1e-6, (s0 - 0.5) / np.where(np.abs(s0 - s1) > 1e-6, s0 - s1, 1.0), 0.5)
            t = np.where(free, np.clip(ts, 0.0, 1.0), t)
        FREE.append(free)
        p = lo + (idx + t[:, None] * np.eye(3)[ax]) * h
        P.append(p)
        cs = []
        for s1, s2 in ((1, 1), (0, 1), (0, 0), (1, 0)):
            c = idx.copy()
            c[:, o1] -= s1
            c[:, o2] -= s2
            cs.append(cid(c[:, 0], c[:, 1], c[:, 2]))
        C.append(np.stack(cs, 1))
        out_dir = np.zeros((len(idx), 3))
        out_dir[:, ax] = np.where(in0, 1.0, -1.0)  # outward: from the inside end to the outside one
        flip.append(out_dir)
    P, C, odir = np.concatenate(P), np.concatenate(C), np.concatenate(flip)
    # the normals: from the generator's nearest surface point to the crossing
    Pt = torch.tensor(P, dtype=torch.float32, device='cuda')
    Q = torch.empty_like(Pt)
    for s0 in range(0, len(P), 1 << 20):
        _, fi, uvw = bvh.unsigned_distance(Pt[s0:s0 + (1 << 20)].contiguous(), return_uvw=True)
        tri = BVH_V[BVH_F[fi.long()].long()]
        Q[s0:s0 + (1 << 20)] = (uvw[..., None] * tri).sum(1)
    Nv = Pt - Q
    Nn = Nv.norm(dim=1, keepdim=True)
    Nv = torch.where(Nn > 1e-9, Nv / Nn.clamp(min=1e-12), torch.zeros_like(Nv))
    Nv = Nv.double()
    # the plane through the slab's own surface, th from the generator's: Q + th·n (the crossing interpolated on the
    # grid lies off it by the linear guess — a stair of its own); where no normal, the interpolated crossing
    Pd = torch.tensor(P, dtype=torch.float64, device='cuda')
    Pd = torch.where((Nn[:, 0] > 1e-9)[:, None], Q.double() + th * h * Nv, Pd)
    FREE = np.concatenate(FREE)
    DC_HELD['free_edges'] = int(FREE.sum())
    if FREE.any():
        # the free crossings: on the blurred grid's 0.5 level, facing down its gradient (trilinear, central differences)
        g = (P[FREE] - lo) / h
        e = np.eye(3)
        grad = np.stack([ndimage.map_coordinates(S, (g + 0.5 * e[k]).T, order=1, mode='nearest')
                         - ndimage.map_coordinates(S, (g - 0.5 * e[k]).T, order=1, mode='nearest') for k in range(3)], 1)
        nrm = np.linalg.norm(grad, axis=1, keepdims=True)
        nf = np.where(nrm > 1e-6, -grad / np.maximum(nrm, 1e-12), 0.0)
        fi_ = torch.tensor(np.nonzero(FREE)[0], device='cuda')
        Nv[fi_] = torch.tensor(nf, dtype=torch.float64, device='cuda')
        Pd[fi_] = torch.tensor(P[FREE], dtype=torch.float64, device='cuda')
    # the QEF per cell: A = Σ n nᵀ, b = Σ n (n · p), m = Σ p
    ucell, inv = torch.unique(torch.tensor(C.reshape(-1), device='cuda'), return_inverse=True)
    inv = inv.reshape(-1, 4)
    nc = len(ucell)
    A = torch.zeros(nc, 3, 3, dtype=torch.float64, device='cuda')
    bq = torch.zeros(nc, 3, dtype=torch.float64, device='cuda')
    ms = torch.zeros(nc, 3, dtype=torch.float64, device='cuda')
    cnt = torch.zeros(nc, dtype=torch.float64, device='cuda')
    nnT = (Nv[:, :, None] * Nv[:, None, :]).reshape(-1, 9)
    nb = Nv * (Nv * Pd).sum(1, keepdim=True)
    for k in range(4):
        A.view(nc, 9).index_add_(0, inv[:, k], nnT)
        bq.index_add_(0, inv[:, k], nb)
        ms.index_add_(0, inv[:, k], Pd)
        cnt.index_add_(0, inv[:, k], torch.ones(len(Pd), dtype=torch.float64, device='cuda'))
    mass = ms / cnt[:, None]
    lamc = (lam * cnt)[:, None, None] * torch.eye(3, dtype=torch.float64, device='cuda')
    x = torch.linalg.solve(A + lamc, bq + (lam * cnt)[:, None] * mass)
    # kept inside the cell
    uc = ucell.long()
    ci = torch.stack([uc // (cells[1] * cells[2]), (uc // cells[2]) % cells[1], uc % cells[2]], 1).double()
    clo = torch.tensor(lo, dtype=torch.float64, device='cuda') + ci * h
    mg = float(os.environ.get('SOLID_DC_MARGIN', '1.5')) * h
    # (held in its cell: below — 2 % inside its walls, so two cells' held vertices never meet on the wall between)
    x_in = torch.minimum(torch.maximum(x, clo + 0.02 * h), clo + 0.98 * h).cpu().numpy()
    x = torch.minimum(torch.maximum(x, clo - mg), clo + h + mg)
    Xv = x.cpu().numpy()
    q = inv.cpu().numpy()                        # [edges, 4] vertex ids, the quad's order
    # split along the shorter diagonal, outward
    d02 = np.linalg.norm(Xv[q[:, 0]] - Xv[q[:, 2]], axis=1)
    d13 = np.linalg.norm(Xv[q[:, 1]] - Xv[q[:, 3]], axis=1)
    use02 = d02 <= d13
    t1 = np.where(use02[:, None], q[:, [0, 1, 2]], q[:, [0, 1, 3]])
    t2 = np.where(use02[:, None], q[:, [0, 2, 3]], q[:, [1, 2, 3]])
    F = np.concatenate([t1, t2])
    od = np.concatenate([odir, odir])
    # turned by the cells' centres, not the vertices (11-01: a vertex held in its cell folds a triangle over, and turned
    # by its own normal it ran against its neighbours — 7,657 edges on the wrecking ball): the four centres around an
    # edge are a square across it, each triangle's normal along the edge, never folded
    Cc = (ci.cpu().numpy() + 0.5) * h
    tn = np.cross(Cc[F[:, 1]] - Cc[F[:, 0]], Cc[F[:, 2]] - Cc[F[:, 0]])
    F = np.where(((tn * od).sum(1) < 0)[:, None], F[:, ::-1], F)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    # a vertex is free past its cell (10-28: held in it, an oblique sheet came in stripes) unless its faces cross others
    # (11-01: 895 faces of the wrecking ball crossed — every analysis counted them — and a vertex free past its cell
    # meets a thin plate's other side without turning its own face over). The crossing faces' vertices, by the
    # analysis's own test, are held in their cells; still crossing, at their cells' centres (the centres' faces cross
    # nothing: a quad per grid edge, one square apart)
    from image_to_3d.output.shape_analysis import crossings
    held = np.zeros(len(Xv), np.int8)                 # 0 free, 1 in its cell, 2 at its centre
    centre = Cc + np.asarray(lo)
    # (11-01, an imported crane cab: 457 pairs of vertices on one place) two cells crossing the same planes — a sharp
    # corner — solve to the same point; read by place their faces are degenerate and their edges non-manifold. Each
    # of them 5 % of a cell towards its own cell's centre
    q = np.round(Xv / (1e-6 * h)).astype(np.int64)
    _, inv_, cnt_ = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    dup = cnt_[inv_.ravel()] > 1
    if dup.any():
        d_ = centre[dup] - Xv[dup]
        Xv[dup] += 0.05 * h * d_ / np.maximum(np.linalg.norm(d_, axis=1, keepdims=True), 1e-12)
    DC_HELD['apart'] = int(dup.sum())
    Ft = torch.tensor(F, dtype=torch.int32, device='cuda')
    near = None                                       # (after the first pass only the faces near what moved are cast)
    edges = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0, return_inverse=True)
    for _ in range(6):
        _, bad = crossings(Xv, F, BVH(torch.tensor(Xv, dtype=torch.float32, device='cuda'), Ft), near, edges)
        vs = np.unique(F[sorted(bad)]) if bad else np.zeros(0, np.int64)
        vs = vs[held[vs] < 2]
        if not len(vs):
            break
        held[vs] += 1
        Xv[vs] = np.where((held[vs] == 1)[:, None], x_in[vs], centre[vs])
        # a moved vertex's faces, and every face within 3 cells of it (a thin plate's other side)
        from scipy.spatial import cKDTree
        hit = cKDTree(Xv[vs]).query(Xv[F].mean(1), distance_upper_bound=3 * h)[0] < np.inf
        near = np.nonzero(hit)[0]
    DC_HELD.update(cell=int((held == 1).sum()), centre=int((held == 2).sum()), crossing=len(bad))
    q = np.round(Xv / (1e-6 * h)).astype(np.int64)
    DC_HELD['on_one_place'] = int(len(q) - len(np.unique(q, axis=0)))
    m = trimesh.Trimesh(Xv, F, process=False)
    if m.volume < 0:
        m.invert()
    return m


def main():
    src, out = sys.argv[1], sys.argv[2]
    R = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    th = float(sys.argv[4]) if len(sys.argv) > 4 else 0.75
    t0 = time.time()
    if src.endswith('.pt'):
        r = torch.load(src, weights_only=False)
        m = trimesh.Trimesh(r['vertices'].float().numpy(), r['faces'].numpy(), process=False)
    else:
        m = trimesh.load(src, process=False)
    V = np.asarray(m.vertices, np.float64)
    Fm = np.asarray(m.faces)
    if os.environ.get('SOLID_PATCH_VIEWS') and os.environ.get('SOLID_PATCH_DEPTH'):
        pv, pf, prec = see_through_patches(V, Fm, os.environ['SOLID_PATCH_VIEWS'], os.environ['SOLID_PATCH_DEPTH'])
        if len(pf):
            Fm = np.concatenate([Fm, pf + len(V)])
            V = np.concatenate([V, pv])
            m = trimesh.Trimesh(V, Fm, process=False)
        print(f'[solidify] see-through holes patched at the witnesses\' consensus depth: {prec}', flush=True)
    h = 1.0 / R
    vlo, vhi = V.min(0), V.max(0)
    lo = vlo - 3 * h
    n = np.ceil((vhi + 3 * h - lo) / h).astype(int)
    global BVH_V, BVH_F
    BVH_V = torch.tensor(V, dtype=torch.float32, device='cuda')
    BVH_F = torch.tensor(np.asarray(m.faces), dtype=torch.int32, device='cuda')
    bvh = BVH(BVH_V, BVH_F)
    dist = np.zeros(n, np.float32)
    xs = torch.arange(n[1], device='cuda', dtype=torch.float32)
    zs = torch.arange(n[2], device='cuda', dtype=torch.float32)
    gy, gz = torch.meshgrid(xs, zs, indexing='ij')
    for i in range(n[0]):                                  # one x-slab of the grid at a time
        p = torch.stack([torch.full_like(gy, float(i)), gy, gz], -1).reshape(-1, 3) * h + torch.tensor(lo, dtype=torch.float32, device='cuda')
        d, _, _ = bvh.unsigned_distance(p, return_uvw=True)
        dist[i] = d.reshape(n[1], n[2]).cpu().numpy()
    t1 = time.time()
    if __import__('os').environ.get('MIRROR', '1') == '1':
        cxi = ((V[:, 0].min() + V[:, 0].max()) / 2 - lo[0]) / h          # the mid-plane, in grid index
        src_i = np.clip(np.round(2 * cxi - np.arange(n[0])).astype(int), 0, n[0] - 1)
        lower = np.arange(n[0]) < cxi
        dist[lower] = dist[src_i[lower]]
        # (11-12 note) the planes and normals dual contouring reads come from the generator's own surface, not from this
        # mirror image: with MIRROR=1 the −X side's shape and planes disagree and it comes out rough all over (a test on
        # the pickup; planes from the mirror image cleaned it). The pipeline runs solidify with MIRROR=0 (make_asset's
        # mirror(): 0 whenever mesh_in is set — every run since 11-02), so it does not arise there
    solid = dist < th * h
    filled = fill_holes(solid)
    t2 = time.time()
    if os.environ.get('SOLID_FILL', 'close') == 'close':
        # the skin's own gaps closed (gaps up to 2 × SOLID_CLOSE voxels bridged), its inside filled (10-18, the user's
        # pick of five on the green owl: "much cleaner" than the skin alone). Tried and dropped the same day: inside by
        # ray parity (the generator's inner partitions flipped it — a rough mass grew past the skin) and carving the
        # solid by the drawings' visual hull (a hollow shell carved is cut away). SOLID_FILL=none: the skin alone
        # (11-02 check, synthetic grids: the closing bridges the space BETWEEN two surfaces — two separate plates up to
        # ~7 voxels apart (~6 at 45°) became one solid — but not a hole THROUGH a thin skin: a ball fits on either side
        # of it, a hole 1 voxel in radius stayed open at 1, 2, 3 and 5 iterations. So only the inside it encloses is
        # filled, not its bridges: two parts near each other stay two. SOLID_BRIDGE=1: the bridges kept, as before)
        cl = ndimage.binary_closing(solid, iterations=int(os.environ.get('SOLID_CLOSE', '3')))
        ins = fill_holes(cl)
        if os.environ.get('SOLID_BRIDGE', '0') != '1':
            ins &= ~cl
        n_fill = int((ins & ~filled).sum())
        filled |= ins
        print(f'[solidify] the skin\'s inside filled: +{n_fill:,} voxels ({time.time() - t2:.0f} s)', flush=True)
    # the distance itself, offset by the slab half-thickness, is the field (negative inside): contouring it lands
    # between grid points where the surface really is — no stair steps (a 0/1 grid, even blurred, leaves them as
    # diagonal ribs, and QEM then sees no flat panel anywhere); filled cavities count as deep inside
    # the level contoured at least SOLID_LEVEL voxels off the surface, then the vertices moved back in to `th` (10-21,
    # a car's bonnet in bands like contour lines): the unsigned distance folds at the surface, and a level under one
    # voxel off it has grid edges whose inner end lies past the fold — the crossing shifts with where the grid falls
    if os.environ.get('SOLID_EXTRACT', 'dc') == 'dc':
        # the topology from the slab SOLID_LEVEL voxels thick (as marching cubes contours it): at the half-thickness
        # (0.375 voxel) a sheet oblique to the grid lies between its points — a crossing on the wrong side, two planes
        # of one cell facing apart, the vertex pulled onto the sheet; the planes stay at the half-thickness
        lv = max(th, float(os.environ.get('SOLID_LEVEL', '1.25')))
        # (11-02: the Untitled glb's closed surface held 4 shells inside the body — cavities the thicker slab and the
        # diagonal points sealed after the filling above; Blender's normals_make_consistent turned each outward, so the
        # final mesh had faces inside it facing the wrong way and the analysis's volume +2.67 m³) the grid filled again
        # after each change, until the diagonal fix adds nothing — no cavity is left to contour
        g, n_wc, n_cav = filled | (dist < lv * h), 0, 0
        te = time.time()
        vw = None
        if os.environ.get('SOLID_ESCAPE_SEEN', '1') == '1' and os.environ.get('SOLID_PATCH_VIEWS'):
            vw = (lo, h, os.environ['SOLID_PATCH_VIEWS'])        # (the drawn views; an imported mesh has none)
        g, n_esc, esc_t = escape_fill(g, views=vw)
        print(f'[solidify] the hollows left as skins filled (seeing out along under {esc_t:.0%} of the 26 directions, '
              f'mostly walled): +{n_esc:,} voxels '
              f'({time.time() - te:.0f} s)', flush=True)
        for _ in range(4):
            g_ = fill_holes(g)
            n_cav += int((g_ & ~g).sum())
            g, k_ = well_composed(g_)
            n_wc += k_
            if not k_:
                break
        out_m = dual_contour(g, dist, lo, h, th, bvh, lv)
        if os.environ.get('SOLID_LOOSE', '1') == '1' and os.environ.get('SOLID_PATCH_VIEWS'):
            kf, lrec = unshown_pieces(np.asarray(out_m.vertices, np.float64), np.asarray(out_m.faces),
                                      os.environ['SOLID_PATCH_VIEWS'])
            if not kf.all():
                out_m.update_faces(kf)
                out_m.remove_unreferenced_vertices()
            print(f'[solidify] loose pieces removed (seen alone off the drawing\'s object in two views, on it in none; '
                  f'a piece no view sees alone stays): {lrec}', flush=True)
        out_m.export(out)
        print(f'[solidify] grid {n.tolist()} (voxel {h:.5f}), solid {solid.sum():,} → filled {filled.sum():,} voxels '
              f'({t1 - t0:.0f} s distance); {n_cav:,} voxels of cavities sealed by the slab filled; '
              f'{n_wc:,} points added where the solid touched across a diagonal; dual '
              f'contouring {len(out_m.faces):,} faces, vertices held from crossing {DC_HELD}, watertight '
              f'{out_m.is_watertight} ({time.time() - t0:.0f} s) → {out}',
              flush=True)
        return
    lv = max(th, float(os.environ.get('SOLID_LEVEL', '1.25')))
    field = np.where(filled & ~solid, -h, dist - lv * h).astype(np.float32)
    verts, faces, _, _ = measure.marching_cubes(field, 0.0)
    verts = verts * h + lo
    out_m = trimesh.Trimesh(verts, faces[:, ::-1], process=True)   # (skimage winds inward for a filled solid)
    if out_m.volume < 0:
        out_m.invert()
    if lv > th:
        # moved back in to `th` along the distance's own gradient (unit length, unfolded at the level contoured —
        # the mesh's vertex normals on marching-cubes slivers turned faces over), read at each vertex by central
        # differences of the grid; the filled cavity's flat -h and the slab are not where these vertices sit
        g = (out_m.vertices - lo) / h
        e = np.eye(3)
        grad = np.stack([ndimage.map_coordinates(dist, (g + 0.5 * e[k]).T, order=1, mode='nearest')
                         - ndimage.map_coordinates(dist, (g - 0.5 * e[k]).T, order=1, mode='nearest') for k in range(3)], 1) / h
        nrm = np.linalg.norm(grad, axis=1, keepdims=True)
        ok = nrm[:, 0] > 0.5                       # (a ridge of the distance: two surfaces equally near — left as it is)
        step = np.where(ok[:, None], grad / np.maximum(nrm, 1e-9), 0.0)
        out_m.vertices = out_m.vertices - step * ((lv - th) * h)
    out_m.export(out)
    print(f'[solidify] grid {n.tolist()} (voxel {h:.5f}), solid {solid.sum():,} → filled {filled.sum():,} voxels '
          f'({t1 - t0:.0f} s distance); {len(out_m.faces):,} faces, watertight {out_m.is_watertight} '
          f'({time.time() - t0:.0f} s) → {out}', flush=True)


if __name__ == '__main__':
    main()
