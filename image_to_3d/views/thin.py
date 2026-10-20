"""Thin parts of a mask (lines, wires, struts): where they are and how wide — shared by image_to_3d/views/prepare_views.py (made
wide enough for the generator to see) and lines.py (rebuilt as tubes at their real width).

thin_skeleton(mask, max_w) → (skeleton bool, width float): the medial axis of the mask where the local width (twice
the distance to the outline) is at most max_w pixels; width holds that local width on those pixels (0 elsewhere).
"""
import numpy as np
from scipy import ndimage
from skimage.morphology import medial_axis


def thin_skeleton(mask, max_w):
    # rng fixed (10-15): medial_axis breaks ties in a random pixel order unless seeded — the same sheet and seed gave
    # 2 029 vs 2 019 thickened pixels and a 1 126 vs 1 130 cell structure from run to run
    skel, dist = medial_axis(mask, return_distance=True, rng=0)
    width = 2 * dist
    thin = skel & (width <= max_w)
    # a body's own medial axis near its outline is short and wide; a line's runs on: keep runs of ≥ 6 px
    lab, n = ndimage.label(thin, np.ones((3, 3)))
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        keep = np.zeros(n + 1, bool)
        keep[1:] = sizes >= 6
        thin = keep[lab]
    return thin, np.where(thin, width, 0.0)


def thicken(rgb, mask, target_w):
    """Lines narrower than target_w pixels drawn target_w wide (colour from the nearest original object pixel).
    → (rgb, mask, added): added = the pixels made object here (to be taken away again after generation)."""
    if target_w <= 1.5:
        return rgb, mask, np.zeros_like(mask)
    skel, w = thin_skeleton(mask, target_w)
    if not skel.any():
        return rgb, mask, np.zeros_like(mask)
    r = target_w / 2
    near = ndimage.distance_transform_edt(~skel) <= r
    added = near & ~mask
    _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    rgb = rgb.copy()
    rgb[added] = rgb[iy[added], ix[added]]
    return rgb, mask | added, added
