"""Each view's scale and position in its frame fitted so that the views agree in 3D under the cameras they are given to
(prepare_views.py VIEW_FRAME=coherent; 10-21 user — the experimental path, the default framing kept).

Why: prepare_views frames every view at one object height in pixels — an orthographic assumption — but the cameras
are perspective (20°, 3.12 from the centre): what stands nearer a camera looks bigger. A long object's front and rear
views have its ends near their cameras, its side view its flank; at one pixel height they point to different heights
in 3D (a car: the generated shape fell short of the drawings at the bottom by 20 / 15 / 5 px in front / side / rear,
the wheels' contact patches cut flat where the views disagreed).

How: the cameras stay the shipped rig (what Pixal3D was trained with); only the pictures move. The front is the gauge
(as given); every other drawn view gets a scale s about its object's centre and a shift (tx, ty) in pixels — those
that make the views' visual hull, seen through each camera, fill each view's outline best (silhouette coherence,
cameras.Hull: Hernández, Schmitt & Cipolla, PAMI 2007), by coordinate search, coarse then fine. Stand-ins follow the
view they were made from (the mirrored side its side, with the shift mirrored; a rear made from the front the front).
"""
import json
import os

import numpy as np
import torch

S_RANGE = float(os.environ.get('FRAME_S', '0.15'))     # scale searched within 1 ± this
T_RANGE = float(os.environ.get('FRAME_T', '40'))       # shift searched within ± this many px of the 1024 frame
# FRAME_PITCH=1 (10-21, second experiment): each drawn view's camera elevation fitted too (cameras.camera pitch,
# positive looking down) within P_RANGE degrees — photos are taken from standing height, the rig is at eye level;
# written into views/transforms.json, which stage 0 starts from
# per view (1) let the hull coherence turn each camera on its own — 10-21 on the car it took the side to 30° and the
# front to −8° (0.987, the shape far worse); shared: one elevation for every view (one photographer's height)
FRAME_PITCH = os.environ.get('FRAME_PITCH', '0') == '1'
SHARED_PITCH = os.environ.get('FRAME_PITCH', '0') == 'shared'
P_RANGE = (float(os.environ.get('FRAME_P0', '-5')), float(os.environ.get('FRAME_P1', '30')))
G = 256                                                # the masks' size for the search (Hull's S)


def _mask(im, f, ox, oy, S):
    """The view's alpha as placed (scale f, top-left ox, oy in the S frame), sampled onto a G² grid (bool, cuda)."""
    a = torch.tensor(np.asarray(im)[..., 3] > 127, dtype=torch.float32, device='cuda')[None, None]
    H_, W_ = a.shape[-2:]
    c = (torch.arange(G, device='cuda', dtype=torch.float32) + 0.5) * S / G
    sx = (c - ox) / f
    sy = (c - oy) / f
    gx = sx / W_ * 2 - 1
    gy = sy / H_ * 2 - 1
    grid = torch.stack(torch.meshgrid(gy, gx, indexing='ij')[::-1], -1)[None]
    return torch.nn.functional.grid_sample(a, grid, mode='bilinear', padding_mode='zeros', align_corners=False)[0, 0] > 0.5


def fit(views, place, names, real, S):
    """views: {kind: RGBA cut}, place: {kind: [f, ox, oy]} as framed → (place refitted, record). FRAME_PITCH=shared:
    the one elevation shared by every view searched outside, each candidate's scale / shift fitted inside."""
    if not SHARED_PITCH:
        return fit_at(views, place, names, real, S, 0.0)
    best = None
    for pd in list(np.arange(P_RANGE[0], P_RANGE[1] + 1e-9, 2.5)):
        r = fit_at(views, place, names, real, S, float(pd), quiet=True)
        if best is None or r[1].get('coherence_after', 0) > best[1].get('coherence_after', 0):
            best = r
    p0 = best[1]['shared_pitch']
    for pd in np.arange(p0 - 2.0, p0 + 2.0 + 1e-9, 0.5):
        r = fit_at(views, place, names, real, S, float(pd), quiet=True)
        if r[1].get('coherence_after', 0) > best[1]['coherence_after']:
            best = r
    print(f'[frame_fit] shared elevation {best[1]["shared_pitch"]}°: coherence {best[1]["coherence_before"]} → '
          f'{best[1]["coherence_after"]}: {best[1]["views"]}', flush=True)
    return best


def fit_at(views, place, names, real, S, pitch0, quiet=False):
    """The fit with every camera at elevation pitch0 (degrees, positive looking down)."""
    from image_to_3d.camera.cameras import Hull, camera
    rig = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'camera', 'rig_4views.json')))
    frames = {fr['file_path']: np.array(fr['transform_matrix']) for fr in rig['frames']}
    fov = float(rig['camera_angle_x'])
    kinds = [k for k in ('front', 'right', 'rear', 'left') if k in real and k in views and names[k] in frames]
    if len(kinds) < 2:
        return place, {'fitted': False, 'why': 'fewer than two drawn views on the rig'}
    H = Hull([{'alpha': torch.zeros(G, G, device='cuda'), 'fov': fov} for _ in kinds], k=128, S=G)
    cams = [camera(frames[names[k]], pitch=pitch0) for k in kinds]
    cam0 = list(cams)
    ids = list(range(len(kinds)))
    size = {k: (views[k].width, views[k].height) for k in kinds}
    par = {k: [1.0, 0.0, 0.0, 0.0] for k in kinds}            # s, tx, ty, pitch (deg)

    def placed(k, p):
        f0, ox0, oy0 = place[k]
        w0, h0 = size[k][0] * f0, size[k][1] * f0
        cx, cy = ox0 + w0 / 2 + p[1], oy0 + h0 / 2 + p[2]
        f = f0 * p[0]
        return f, cx - size[k][0] * f / 2, cy - size[k][1] * f / 2

    def coherence():
        return H.coherence(cams, ids)[0]

    for i, k in enumerate(kinds):
        H.alpha[i] = _mask(views[k], *placed(k, par[k]), S)
    before = coherence()

    def search():
        """Coordinate search over each non-front view's (s, tx, ty): the whole range coarse, then fine around it."""
        for steps in ((0.02, 8.0), (0.005, 2.0)):
            for _ in range(2):
                for i, k in enumerate(kinds):
                    s0 = par['front'][0]
                    coarse = steps[0] == 0.02
                    ranges = [(s0 * (1 - S_RANGE), s0 * (1 + S_RANGE), steps[0]), (-T_RANGE, T_RANGE, steps[1]),
                              (-T_RANGE, T_RANGE, steps[1]), (P_RANGE[0], P_RANGE[1], 2.5 if coarse else 0.5)]
                    for j, (lo, hi, st) in enumerate(ranges):
                        if (k == 'front' and j < 3) or (j == 3 and not FRAME_PITCH):
                            continue                           # the front's scale and place: the gauge
                        H.alpha[i] = _mask(views[k], *placed(k, par[k]), S)
                        cams[i] = camera(cam0[i], pitch=par[k][3])
                        best = (coherence(), par[k][j])
                        grid = np.arange(lo, hi + 1e-9, st) if coarse else np.arange(par[k][j] - 3 * st, par[k][j] + 3 * st + 1e-9, st)
                        for x in grid:
                            p = list(par[k])
                            p[j] = float(x)
                            H.alpha[i] = _mask(views[k], *placed(k, p), S)
                            cams[i] = camera(cam0[i], pitch=p[3])
                            sc = coherence()
                            if sc > best[0] + 1e-6:
                                best = (sc, float(x))
                        par[k][j] = best[1]
                        H.alpha[i] = _mask(views[k], *placed(k, par[k]), S)
                        cams[i] = camera(cam0[i], pitch=par[k][3])

    search()
    # the object kept inside the generator's cube (10-21, first run: the front held as given and the side scaled ×1.13
    # made the car longer than the cube — the generated shape was cut at both ends): all views scaled together so the
    # largest extent is no larger than the default framing's; the views' ratios — what the fit found — stay
    lim = max(max(size[k]) * place[k][0] for k in kinds)
    ext = max(max(size[k]) * placed(k, par[k])[0] for k in kinds)
    g = min(1.0, lim / ext)
    if g < 1:
        for i, k in enumerate(kinds):
            par[k] = [par[k][0] * g, par[k][1] * g, par[k][2] * g, par[k][3]]
            H.alpha[i] = _mask(views[k], *placed(k, par[k]), S)
        search()                                               # the whole search again, the front at its new scale
    for i, k in enumerate(kinds):
        H.alpha[i] = _mask(views[k], *placed(k, par[k]), S)
    after = coherence()
    out = dict(place)
    for k in kinds:
        out[k] = list(placed(k, par[k]))
    # stand-ins follow the view they were made from
    if 'left' in views and 'left' not in kinds and 'right' in kinds:
        p = par['right']
        out['left'] = list(placed_from(place['left'], views['left'].size, (p[0], -p[1], p[2])))
    if 'rear' in views and 'rear' not in kinds and 'front' in kinds:
        p = par['front']
        out['rear'] = list(placed_from(place['rear'], views['rear'].size, (p[0], -p[1], p[2])))
    pitch = {k: float(par[k][3]) + pitch0 for k in kinds}
    if 'left' in views and 'left' not in kinds and 'right' in kinds:
        pitch['left'] = pitch['right']
    if 'rear' in views and 'rear' not in kinds and 'front' in kinds:
        pitch['rear'] = pitch['front']
    rec = {'fitted': True, 'common_scale': round(g, 4), 'pitch': pitch if (FRAME_PITCH or pitch0) else {}, 'shared_pitch': pitch0,
           'views': {k: {'s': round(float(par[k][0]), 4), 'tx': round(float(par[k][1]), 1), 'ty': round(float(par[k][2]), 1),
                         'pitch': round(float(par[k][3]), 1)} for k in kinds},
           'coherence_before': round(before, 4), 'coherence_after': round(after, 4)}
    if not quiet:
        print(f'[frame_fit] silhouette coherence {before:.4f} → {after:.4f}: {rec["views"]}', flush=True)
    return out, rec


def placed_from(pl, wh, p):
    f0, ox0, oy0 = pl
    cx, cy = ox0 + wh[0] * f0 / 2 + p[1], oy0 + wh[1] * f0 / 2 + p[2]
    f = f0 * p[0]
    return f, cx - wh[0] * f / 2, cy - wh[1] * f / 2
