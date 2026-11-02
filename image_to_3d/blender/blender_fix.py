"""Blender clean-up of a prepared mesh (run by Windows Blender: blender.exe -b --python blender_fix.py -- <args>).

args: <in.ply> <out.ply> <out.blend> <faces target> [sub=<levels, 0>] [crease=<°, 35>] [planar=<°, 0>] [rails=<rails.json>]
      [holes=<edges, 64; 0 = none — rails.py fills them on the GPU>] [sym=<1 | 0>] [weights=<lod_weights.npz> protect=<1>]

  1 merge by distance (vertices closer than 1e-5 of the unit cube)
  2 symmetrize from +X: the side the side view saw (its camera sits at +X of the generator's frame) is copied onto the
    side no view saw — a yacht is mirror-symmetric, the unseen side is only the model's guess
  3 fill the holes left (up to `holes` edges round)
  4 normals outward
  5 (subdivision levels > 0) edges folded more than the crease angle get full crease, then Catmull-Clark subdivision:
    the surface densified and rounded where it curves, the creased edges kept sharp
  6 decimate (collapse = QEM, symmetric about X, triangulated) to the face target: an edge collapses where it changes
    the shape least — flat and straight runs end up in few large triangles, curves and folds keep dense ones (the
    adaptive density of a hand-made or Meshy mesh); with weights= the vertices lod_weights.py protects are spared
  7 (planar > 0) neighbouring faces within that angle of each other dissolved into one polygon and re-triangulated:
    what QEM left of a flat panel becomes a handful of long triangles
  8 (rails) the straight railing paths of rails.py built as tubes (top rail r = 2.4 cm, stanchions r = 1.8 cm every
    1.2 m down to the deck below, found by a ray; physical sizes through mpu=<metres per unit>, default 20 — the
    20 m yacht) in a separate object, exported next to the hull as <out>_rails.ply
Saved as .ply (for bake.py) and .blend (to open and carve by hand). Axes unchanged (the generator's).
"""
import sys
import time

import bpy


a = sys.argv[sys.argv.index('--') + 1:]
src, out, blend, target = a[0], a[1], a[2], int(a[3])
opt = dict(x.split('=', 1) for x in a[4:])
levels = int(opt.get('sub', 0))
crease_deg = float(opt.get('crease', 35))
planar_deg = float(opt.get('planar', 0))
rails_js = opt.get('rails')
sym = opt.get('sym', '1') != '0'          # sym=0: an object that is not mirror-symmetric — left as generated
hole_sides = int(opt.get('holes', 64))
mpu = float(opt.get('mpu', 20))          # metres per unit (railing sizes are physical: 2.4 cm rail, 1.8 cm post, 1.2 m pitch)
U = lambda metres: metres / mpu
t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.ply_import(filepath=src, forward_axis='Y', up_axis='Z')
ob = bpy.context.selected_objects[0]
bpy.context.view_layer.objects.active = ob
ob.name = 'asset'


def faces():
    """Triangles (a quad from the subdivision counts two, as the exported mesh has them)."""
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


print(f'[blender] imported {faces():,} faces', flush=True)
# centre the beam on x = 0 (the mirror plane) — the coordinates in one array (foreach_get / foreach_set), not a Python
# loop over a million vertices (10-15 time)
import numpy as np
_co = np.empty(len(ob.data.vertices) * 3, dtype=np.float64)
ob.data.vertices.foreach_get('co', _co)
_co = _co.reshape(-1, 3)
cx = (_co[:, 0].min() + _co[:, 0].max()) / 2
_co[:, 0] -= cx
ob.data.vertices.foreach_set('co', _co.ravel())
ob.data.update()
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.remove_doubles(threshold=1e-5)
if sym:
    bpy.ops.mesh.symmetrize(direction='POSITIVE_X', threshold=1e-4)
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.remove_doubles(threshold=1e-5)
if hole_sides > 0:
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.fill_holes(sides=hole_sides)
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.normals_make_consistent(inside=False)
bpy.ops.object.mode_set(mode='OBJECT')
print(f'[blender] symmetrized, filled: {faces():,} faces ({time.time() - t0:.0f} s)', flush=True)
if levels > 0:
    import math
    # Blender's own operators (C) for selecting sharp edges and creasing them — a Python loop over millions of edges
    # held the machine for minutes
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_mode(type='EDGE')
    bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.mesh.edges_select_sharp(sharpness=math.radians(crease_deg))
    bpy.ops.transform.edge_crease(value=1.0)
    bpy.ops.object.mode_set(mode='OBJECT')
    n = sum(1 for e in ob.data.edges if e.select)
    md = ob.modifiers.new('subdivide', 'SUBSURF')
    md.levels = md.render_levels = levels
    md.use_creases = True
    md.boundary_smooth = 'PRESERVE_CORNERS'
    bpy.ops.object.modifier_apply(modifier=md.name)
    print(f'[blender] creased {n:,} edges > {crease_deg:.0f}°, subdivided ×{levels}: {faces():,} faces ({time.time() - t0:.0f} s)', flush=True)
if faces() > target:
    md = ob.modifiers.new('decimate', 'DECIMATE')
    md.decimate_type = 'COLLAPSE'
    md.ratio = target / faces()
    if opt.get('weights'):
        # (11-02 user) lod_weights.py's per-vertex protection (thin walls, folds, open and part boundaries), matched by
        # position (the clean-up above renumbered the vertices), read inverted: a weight spares the vertex — measured on
        # Blender 5.0: exactly 1 locks it, under 1 a graded sparing; factor = protect=<…, 1>
        from mathutils import kdtree
        z = np.load(opt['weights'])
        P_, W_ = z['pos'].astype(np.float64), z['w'].astype(np.float64)
        P_[:, 0] -= cx
        kd = kdtree.KDTree(len(P_))
        for i_, p_ in enumerate(P_):
            kd.insert(p_, i_)
        kd.balance()
        q_ = np.round(np.array([W_[kd.find(v.co)[1]] for v in ob.data.vertices]) * 20) / 20
        vg = ob.vertex_groups.new(name='protect')
        for lv in np.unique(q_[q_ > 0]):
            vg.add(np.nonzero(q_ == lv)[0].tolist(), float(lv), 'REPLACE')
        md.vertex_group = 'protect'
        md.invert_vertex_group = True
        md.vertex_group_factor = float(opt.get('protect', 1.0))
        print(f'[blender] protection: {int((q_ > 0.45).sum()):,} of {len(q_):,} vertices over 0.45, factor '
              f'{md.vertex_group_factor} ({time.time() - t0:.0f} s)', flush=True)
    md.use_symmetry = sym
    md.symmetry_axis = 'X'
    md.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=md.name)
print(f'[blender] decimated: {faces():,} faces ({time.time() - t0:.0f} s)', flush=True)
if planar_deg > 0:
    import math
    md = ob.modifiers.new('planar', 'DECIMATE')
    md.decimate_type = 'DISSOLVE'
    md.angle_limit = math.radians(planar_deg)
    md.delimit = {'NORMAL'}
    bpy.ops.object.modifier_apply(modifier=md.name)
    md = ob.modifiers.new('tri', 'TRIANGULATE')
    md.quad_method = 'BEAUTY'
    md.ngon_method = 'BEAUTY'
    bpy.ops.object.modifier_apply(modifier=md.name)
    print(f'[blender] planar {planar_deg}°: {faces():,} faces ({time.time() - t0:.0f} s)', flush=True)
if any(len(p.vertices) != 3 for p in ob.data.polygons):   # (symmetrize / hole filling leave quads and n-gons)
    md = ob.modifiers.new('tri_out', 'TRIANGULATE')
    bpy.ops.object.modifier_apply(modifier=md.name)
_co = np.empty(len(ob.data.vertices) * 3, dtype=np.float64)
ob.data.vertices.foreach_get('co', _co)
_co = _co.reshape(-1, 3)
_co[:, 0] += cx
ob.data.vertices.foreach_set('co', _co.ravel())
ob.data.update()
bpy.ops.object.select_all(action='DESELECT')
ob.select_set(True)
bpy.ops.wm.ply_export(filepath=out, forward_axis='Y', up_axis='Z', export_normals=False, export_uv=False,
                      export_colors='NONE', ascii_format=False, export_selected_objects=True)
if rails_js:
    import json
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(ob, dg)
    paths = json.load(open(rails_js))['paths']
    cu = bpy.data.curves.new('rails', 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = U(0.024)
    cu.bevel_resolution = 2
    cu.use_fill_caps = True
    posts = bpy.data.curves.new('posts', 'CURVE')
    posts.dimensions = '3D'
    posts.bevel_depth = U(0.018)
    posts.bevel_resolution = 1
    posts.use_fill_caps = True
    n_posts = 0
    for pth in paths:
        pts = [Vector(p) for p in pth]
        sp = cu.splines.new('POLY')
        sp.points.add(len(pts) - 1)
        for i, p in enumerate(pts):
            sp.points[i].co = (p.x, p.y, p.z, 1)
        # stanchions every 0.06 along the path (and at its ends), each down to the first surface below
        L = [0.0]
        for i in range(1, len(pts)):
            L.append(L[-1] + (pts[i] - pts[i - 1]).length)
        k = max(1, round(L[-1] / U(1.2)))
        for j in range(k + 1):
            s_ = L[-1] * j / k
            i = max(1, next((q for q in range(1, len(L)) if L[q] >= s_), len(L) - 1))
            u = (s_ - L[i - 1]) / max(1e-9, L[i] - L[i - 1])
            top = pts[i - 1].lerp(pts[i], u)
            hit, _, _, d = tree.ray_cast(top - Vector((0, U(0.026), 0)), Vector((0, -1, 0)), U(2.0))
            if hit is None:
                continue
            ps = posts.splines.new('POLY')
            ps.points.add(1)
            ps.points[0].co = (hit.x, hit.y - U(0.01), hit.z, 1)
            ps.points[1].co = (top.x, top.y, top.z, 1)
            n_posts += 1
    objs = []
    for c in (cu, posts):
        o = bpy.data.objects.new(c.name, c)
        bpy.context.scene.collection.objects.link(o)
        objs.append(o)
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.convert(target='MESH')
    bpy.ops.object.join()
    rob = bpy.context.view_layer.objects.active
    rob.name = 'rails'
    bpy.ops.object.modifier_add(type='TRIANGULATE')
    bpy.ops.object.modifier_apply(modifier=rob.modifiers[-1].name)
    bpy.ops.wm.ply_export(filepath=out[:-4] + '_rails.ply', forward_axis='Y', up_axis='Z', export_normals=False,
                          export_uv=False, export_colors='NONE', ascii_format=False, export_selected_objects=True)
    print(f'[blender] rails: {len(paths)} runs, {n_posts} stanchions, {len(rob.data.polygons):,} faces ({time.time() - t0:.0f} s)', flush=True)
bpy.ops.wm.save_as_mainfile(filepath=blend)
print(f'[blender] done {time.time() - t0:.0f} s → {out}', flush=True)
