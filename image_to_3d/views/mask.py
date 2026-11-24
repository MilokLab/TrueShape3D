"""The object's mask on a sheet or a cut-out view — shared by panels.py and image_to_3d/views/prepare_views.py.

object_mask(image) → (mask, info):
  alpha      a real transparent background is the best mask there is: used as given when ≥ 2 % of the pixels are
             transparent (specks dropped, tiny holes filled) — except an opaque piece that fills its own box (≥ 98 %):
             a photo pasted on a transparent canvas, not an object's outline (10-21: a collage of three car photos
             on transparent gaps read as three rectangles, the cars never found) — inside it BiRefNet general decides.
             A soft matte is no cutout (11-24 user: a biplane sheet whose alpha held no opaque pixel at all, 32 % of
             the sheet half-transparent — the mask at alpha ≥ 128 swelled, its struts' gaps filled, and the panel roles
             and the view cut-outs read that): where most of the pixels the alpha keeps are half-transparent, the
             sheet over mid-grey goes to BiRefNet general as an opaque sheet does
  birefnet   otherwise BiRefNet general (ZhengPeng7/BiRefNet, MIT, weights MIT — THIRD_PARTY_NOTICES.md) alone, as it
             is: no colour test, no SAM, no shadow or hole rules on top (user's decision 10-18 after three sheets: a
             paraglider on chroma green — its lines kept as object; an owl on a park-bench photo — the owl alone, a
             sharp outline; five dark owls on a dark gradient with shadows and captions — the owls only). The colour /
             SAM 2.1 / SAM 3 / u2net judges before it were taken out in the 10-18 optimisation (never used again);
             they are in git history before that commit.
"""
import os

import numpy as np
from PIL import Image
from scipy import ndimage

from image_to_3d import paths

BIREFNET_DIR = paths.BIREFNET   # ZhengPeng7/BiRefNet (MIT)
_BG = {}


def bg_model_mask(image):
    """BiRefNet general's mask of the image (bool), the model loaded once per process, PyTorch fp16 on the GPU
    (10-18 optimisation: 0.25 s an image against 25 s for rembg's ONNX on the CPU, RAM 1.6 GB against 8.4 GB,
    VRAM ≈ 2.5 GB, mask IoU 0.999 with the CPU's)."""
    if 'run' not in _BG:
        import torch
        from transformers import AutoModelForImageSegmentation
        from image_to_3d import held
        net = held('birefnet', lambda: paths.built(lambda: AutoModelForImageSegmentation.from_pretrained(BIREFNET_DIR, trust_remote_code=True)))
        net = net.to('cuda', torch.float16).eval()
        mean = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1)

        def run(im):
            # the model card's way: 1024², ImageNet mean / std, the last output's sigmoid, back to the image's size
            x = torch.from_numpy(np.asarray(im.resize((1024, 1024), Image.BILINEAR), np.float32) / 255)
            x = ((x.permute(2, 0, 1)[None].cuda() - mean) / std).half()
            with torch.no_grad():
                p = net(x)[-1].sigmoid().float()
            p = torch.nn.functional.interpolate(p, size=(im.height, im.width), mode='bilinear')[0, 0]
            return (p > 0.5).cpu().numpy()
        _BG['run'] = run
    return _BG['run'](image.convert('RGB'))


def drop_specks(m, frac=2e-4, floor=12):
    """Pieces under 0.02 % of the area (≥ 12 px) dropped by size only — no morphological opening (an opening 3 px
    wide erased every line thinner than 3 px)."""
    lab, n = ndimage.label(m, np.ones((3, 3)))
    if not n:
        return m
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= max(floor, frac * m.size)
    return keep[lab]


def fill_holes(m, tiny=24):
    """Holes of m filled where they are tiny (noise inside a body); a larger enclosed region stays background."""
    holes = ndimage.binary_fill_holes(m) & ~m
    lab, n = ndimage.label(holes)
    if not n:
        return m
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    fill = np.zeros(n + 1, bool)
    fill[1:] = sizes < tiny
    return m | fill[lab]


RECT_FILL = 0.98     # an opaque piece filling this much of its box is a pasted picture (a photo), not an outline


def object_mask(image):
    """image: PIL (any mode) → (bool mask, info dict)."""
    if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
        al = np.asarray(image.convert('RGBA'))[..., 3]
        kept = al > 0
        soft = kept.any() and ((al > 0) & (al < 255)).sum() > 0.5 * kept.sum()
        if soft:
            rgb = np.asarray(image.convert('RGBA')).astype(np.float32)
            w = rgb[..., 3:] / 255.0
            comp = Image.fromarray((rgb[..., :3] * w + 128.0 * (1 - w)).astype(np.uint8), 'RGB')
            return bg_model_mask(comp), {'source': 'birefnet-general (soft alpha)'}
        if (al < 128).mean() >= 0.02:
            m = fill_holes(drop_specks(al >= 128))
            lab, n = ndimage.label(m, np.ones((3, 3)))
            rects = 0
            for i, sl in enumerate(ndimage.find_objects(lab), 1):
                piece = lab[sl] == i
                if piece.mean() >= RECT_FILL and min(piece.shape) >= 64:
                    # a pasted photo: the object inside it from BiRefNet on that rectangle alone (its own 1024²)
                    y, x = sl
                    crop = image.crop((x.start, y.start, x.stop, y.stop))
                    m[sl] = np.where(piece, bg_model_mask(crop), m[sl])
                    rects += 1
            return m, ({'source': 'alpha+birefnet-general', 'pictures': rects} if rects else {'source': 'alpha'})
    return bg_model_mask(image), {'source': 'birefnet-general'}
