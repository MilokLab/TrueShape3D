"""The one camera every stage reads (10-25, docs/PLAN_1025.md §0): the views' transforms.json — Pixal3D's rig (20° field
of view, distance 3.1192, looking at the origin, world Z up, the front camera at −Y), each frame turned by its drawn tilt,
its 1:3 quarter turn and (CAM_PITCH=1) its pitch. The pictures are 1024² and framed by prepare_views.

Frames:
  world      x right (width), y back (length: the front camera at −Y), z up — the cameras' frame (transforms.json)
  generator  x, y up, z forward (nose +z) — the shape, structure.json, the 64³ grids; world = (x, −z, y)
  picture    u right, v down, 1024 px; the unit cube at the origin seen at 1 / (2·d·tan 10°) = 0.909 of the frame

At the origin's depth one generator unit is f/d = 930.9 px (struct_stage's old K = 1024·0.909, the same number) — a point
nearer the camera is larger, farther smaller (perspective): a long object's ends differ by up to ≈ 19 % from K.
"""
import json
import os

import numpy as np

S = 1024


def load(vdir):
    """{file: (c2w 4×4, fov rad)} of a views directory."""
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    return {fr['file_path']: (np.array(fr['transform_matrix'], np.float64), float(fr.get('camera_angle_x', meta['camera_angle_x'])))
            for fr in meta['frames']}


def own_mask(m, speck):
    """a picture's object without its specks: the pieces under `speck` of the biggest piece taken out (one function
    for the camera stage's pitch, 0.002, and the structure stage's ratios, 0.005)"""
    from scipy import ndimage
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sz = np.bincount(lab.ravel())[1:]
    return np.isin(lab, 1 + np.nonzero(sz >= speck * sz.max())[0])


def gen_to_world(p):
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def world_to_gen(p):
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def focal(fov):
    return (S / 2) / np.tan(fov / 2)


def project(cam, pw):
    """World points [..., 3] → picture (u, v) [..., 2] and depth along the line of sight."""
    c2w, fov = cam
    w2c = np.linalg.inv(c2w)
    c = np.asarray(pw, np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    d = np.maximum(-c[..., 2], 1e-6)
    f = focal(fov)
    return np.stack([S / 2 + f * c[..., 0] / d, S / 2 - f * c[..., 1] / d], -1), d


def ray(cam, u, v):
    """The picture pixel's ray: (origin, unit direction) in world."""
    c2w, fov = cam
    f = focal(fov)
    dc = np.stack([(np.asarray(u, np.float64) - S / 2) / f, -(np.asarray(v, np.float64) - S / 2) / f, -np.ones_like(np.asarray(u, np.float64))], -1)
    dw = dc @ c2w[:3, :3].T
    return c2w[:3, 3], dw / np.linalg.norm(dw, axis=-1, keepdims=True)


def on_plane(cam, u, v, axis, value):
    """The world point where the pixel's ray meets the plane world[axis] = value (axis 0 x, 1 y, 2 z)."""
    o, d = ray(cam, u, v)
    t = (value - o[axis]) / np.where(np.abs(d[..., axis]) < 1e-9, 1e-9, d[..., axis])
    return o + t[..., None] * d
