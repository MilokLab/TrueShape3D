"""Similarity alignment of two camera paths (Umeyama, "Least-squares estimation of transformation parameters between
two point patterns", IEEE PAMI 13(4), 1991) — the one thing Depth Anything 3 asked of `evo` (GPL-3.0), written here
from the paper so that evo is not installed (10-19, the release's licence). DA3's `utils/pose_align.py` imports
`evo.core.trajectory.PosePath3D` and calls `PosePath3D(poses_se3=…)`, `.align(ref, correct_scale=True)` and
`.poses_se3` when the witness step hands it the views' cameras; image_to_3d/__init__.py serves this module under
that name. Checked against evo 1.x on random and recorded camera sets: equal to rounding.
"""
import numpy as np


def umeyama(x, y, with_scale=True):
    """R, t, c minimising Σ‖y_i − (c R x_i + t)‖² for points x, y as m × n columns (paper eqs. 34–43)."""
    m, n = x.shape
    mx, my = x.mean(axis=1), y.mean(axis=1)
    xc, yc = x - mx[:, None], y - my[:, None]
    var_x = (xc ** 2).sum() / n                                    # σ²_x (36)
    cov = yc @ xc.T / n                                            # Σ_xy (38)
    u, d, vt = np.linalg.svd(cov)
    if np.count_nonzero(d > np.finfo(d.dtype).eps) < m - 1:        # rank(Σ_xy) ≥ m − 1, or no unique solution
        raise ValueError('degenerate point set: no unique similarity alignment')
    s = np.eye(m)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:                   # S (43): a rotation, not a reflection
        s[-1, -1] = -1
    r = u @ s @ vt                                                 # (40)
    c = float(np.trace(np.diag(d) @ s) / var_x) if with_scale else 1.0   # (42)
    t = my - c * r @ mx                                            # (41)
    return r, t, c


class PosePath3D:
    """The part of evo's PosePath3D that DA3 uses: a list of 4 × 4 camera-to-world poses aligned onto another."""

    def __init__(self, poses_se3=None, **_):
        self.poses_se3 = [np.asarray(p, dtype=float) for p in poses_se3]

    @property
    def positions_xyz(self):
        return np.array([p[:3, 3] for p in self.poses_se3])

    def align(self, traj_ref, correct_scale=False, correct_only_scale=False, n=-1):
        """Move this path onto traj_ref: positions scaled by c, then every pose left-multiplied by [R t]. → (R, t, c)"""
        k = len(self.poses_se3) if n == -1 else n
        r, t, c = umeyama(self.positions_xyz[:k].T, traj_ref.positions_xyz[:k].T, correct_scale or correct_only_scale)
        out = []
        for p in self.poses_se3:
            q = p.copy()
            q[:3, 3] *= c
            if not correct_only_scale:
                q = np.vstack([np.hstack([r, t[:, None]]), [0, 0, 0, 1]]) @ q
            out.append(q)
        self.poses_se3 = out
        return r, t, c
