"""The finished mesh's shading normals: split at its folds, weighted toward its large faces — the vertices stay where they
are (runtime/envs/main/bin/python; bake.py, SHADE_SHARP).

Why (10-28 user: the normals smoothed apart from the geometry — a sharp edge must not go round): the glb's vertex
normals were trimesh's — every face around a vertex averaged, a fold of 90° as well. A panel edge then shades as a
rounded strip and a flat panel's shade wanders toward its small neighbours. Blender's answer is two steps (Smooth by
Angle, the Weighted Normal modifier); its normals do not survive the PLY that carries the mesh to the bake, so the same
two steps are made here, on the baked mesh itself:
  1 smoothing groups  around each vertex, its faces joined across the edges folding less than SHADE_SHARP degrees
                      (an edge with other than two faces is a fold); the vertex is split once per group. The groups
                      are found on the surface's own connectivity (vertices merged by position) — a UV seam is no fold
  2 weights           a group's normal is its faces' normals weighted by area ** SHADE_POW: the large faces of a panel
                      set its shade, the thin strips QEM leaves along an edge do not bend it
The UVs are kept per corner; the face count is unchanged.
"""
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def shade(mesh, sharp_deg=30.0, power=1.0):
    """A trimesh with TextureVisuals → (a new one, vertices split at the folds, its vertex_normals set; stats)."""
    V = np.asarray(mesh.vertices, np.float64)
    F = np.asarray(mesh.faces, np.int64)
    nF = len(F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(area, 1e-30)[:, None]
    # the surface's own vertices: merged by position (the UV seams split them)
    q = np.round(V / max(float(np.ptp(V, 0).max()), 1e-12) * 2 ** 22).astype(np.int64)
    _, top = np.unique(q, axis=0, return_inverse=True)
    top = top.reshape(-1)
    T = top[F]                                                    # faces in surface vertices
    # manifold edges and their two faces
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    fi = np.tile(np.arange(nF), 3)
    key = np.sort(e, 1)
    k = key[:, 0] * (int(top.max()) + 1) + key[:, 1]
    o = np.argsort(k, kind='stable')
    ks = k[o]
    pair = np.nonzero(ks[1:] == ks[:-1])[0]
    lone = np.ones(len(pair), bool)
    lone[1:] &= pair[1:] != pair[:-1] + 1
    lone[:-1] &= pair[:-1] + 1 != pair[1:]
    pair = pair[lone]
    a, b = fi[o[pair]], fi[o[pair + 1]]
    ev = key[o[pair]]
    smooth = (fn[a] * fn[b]).sum(1) >= np.cos(np.radians(sharp_deg))
    # corners: (face, slot) → id f*3+s; across a smooth edge the corners of its two shared vertices are joined
    def corner(f, tv):
        s = np.where(T[f, 0] == tv, 0, np.where(T[f, 1] == tv, 1, 2))
        return f * 3 + s
    a, b, ev = a[smooth], b[smooth], ev[smooth]
    i = np.concatenate([corner(a, ev[:, 0]), corner(a, ev[:, 1])])
    j = np.concatenate([corner(b, ev[:, 0]), corner(b, ev[:, 1])])
    n = 3 * nF
    _, grp = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)
    # a group's normal: its faces' normals by area ** power
    w = (area ** power)[np.repeat(np.arange(nF), 3)]
    gn = np.zeros((grp.max() + 1, 3))
    np.add.at(gn, grp, fn[np.repeat(np.arange(nF), 3)] * w[:, None])
    gn /= np.maximum(np.linalg.norm(gn, axis=1), 1e-30)[:, None]
    # the new vertices: one per (mesh vertex, group) — the UV seams kept, the folds split
    cv = F.reshape(-1)
    pk = cv.astype(np.int64) * (grp.max() + 1) + grp
    uk, inv = np.unique(pk, return_inverse=True)
    src = (uk // (grp.max() + 1)).astype(np.int64)
    g_of = (uk % (grp.max() + 1)).astype(np.int64)
    F2 = inv.reshape(-1, 3)
    vis = mesh.visual
    uv = np.asarray(vis.uv)[src] if getattr(vis, 'uv', None) is not None else None
    out = trimesh.Trimesh(V[src], F2, process=False,
                          visual=trimesh.visual.TextureVisuals(uv=uv, material=vis.material) if uv is not None else None)
    out.vertex_normals = gn[g_of]
    stats = dict(sharp_deg=sharp_deg, power=power, fold_edges=round(float(1 - smooth.mean()), 4),
                 vertices=f'{len(V):,} → {len(src):,}')
    return out, stats
