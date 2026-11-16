"""One make_asset.py run drawn for review: the input views, the stage-1 shape and the final asset, grey
and shaded, under the views' fitted cameras plus two oblique angles (review_render.py's drawing). (runtime/envs/main/bin/python)

Rows: input, the first shape (the ballot), stage 4's second pass (on the default path since 11-11: the one generation on the voted skeleton), stage 5, stage 6, the final asset — where a change came
in shows.
usage: python -m image_to_3d.output.review_stages <run dir> <out.png> [title]
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw
from image_to_3d.paths import label_font

from image_to_3d.camera import cameras as C  # noqa: E402
from image_to_3d.output import review_render as RR  # noqa: E402


def raw_item(path):
    r = torch.load(path, weights_only=False)
    return dict(V=r['vertices'].float().numpy(), F=r['faces'].numpy().astype(np.int32), col=None)


def main():
    run, out = sys.argv[1:3]
    title = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(os.path.abspath(run))
    rec = json.load(open(os.path.join(run, 'make_asset.json')))
    vdir = os.path.join(run, rec.get('views_dir', 'views'))
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    real = json.load(open(os.path.join(vdir, 'views.json')))['real']
    frames = [fr for fr in meta['frames'] if fr['file_path'] in real]
    fov = float(meta['camera_angle_x'])
    cams = [np.array(fr['transform_matrix']) for fr in frames]
    names = {'view00_azim000.png': '정면', 'view01_azim090.png': '측면', 'view02_azim180.png': '후면', 'view04_top.png': '평면도'}
    front = np.array(meta['frames'][0]['transform_matrix'])
    cams += [C.camera(front, 35.0, 20.0, 0.0), C.camera(front, 145.0, 25.0, 0.0)]
    labels = [names.get(fr['file_path'], fr['file_path']) for fr in frames] + ['비스듬히(앞)', '비스듬히(뒤)']
    T = 320
    inputs = []
    for fr in frames:
        a = Image.open(os.path.join(vdir, fr['file_path'])).convert('RGBA')
        bg = Image.new('RGBA', a.size, (40, 40, 44, 255))
        bg.alpha_composite(a)
        inputs.append(bg.convert('RGB').resize((T, T)))
    rows = [('입력', inputs)]
    # (10-26) ballot → first shape → 4 whole → 5 detail → 6 check and alignment (a row only where its shape exists)
    rows_ = (('s1/raw.pt', '1차 형상\n(투표함)'), ('g2/raw.pt', '4단계\n전체 재생성'), ('s5d/shape.pt', '5단계\n디테일'),
             ('s6/shape.pt', '6단계\n검사·정렬'))
    try:
        vf = bool(json.load(open(os.path.join(run, 'make_asset.json'))).get('vote_first'))
    except (OSError, ValueError):
        vf = False
    if vf:
        # (11-13, the default path) the shape on the skeleton as it is, then again on the voted skeleton (only when
        # the ballot changed it)
        rows_ = (('s1/raw.pt', '1차 형상\n(뼈대 그대로)'), ('g2/raw.pt', '형상 재생성\n(투표 반영)'), ('s5d/shape.pt', '5단계\n디테일'),
                 ('s6/shape.pt', '6단계\n검사·정렬'))
    for rel_, lab_ in rows_:
        pth = os.path.join(run, rel_)
        if not os.path.exists(pth):
            continue
        it = raw_item(pth)
        it['col'] = np.full((len(it['V']), 3), 0.7, np.float32)
        D = RR.Draw([it])
        rows.append((lab_, [D.image(c, fov, grey=True).resize((T, T)) for c in cams]))
        del D
        torch.cuda.empty_cache()
    glb, ply = os.path.join(run, 'lod0.glb'), os.path.join(run, 'final.ply')
    items = None
    if os.path.exists(glb) and (not os.path.exists(ply) or os.path.getmtime(glb) >= os.path.getmtime(ply)):
        items = RR.load(glb)
    elif os.path.exists(ply):
        # the shape alone (the web page's shape button stops before the texture): what shape.glb holds, in the stage
        # meshes' frame — final.ply with the rails and tubes beside it (11-04 user: a post in the glb, none on this page)
        import trimesh
        items = []
        for f in (ply, os.path.join(run, 'final_rails.ply'), os.path.join(run, 'final_lines.ply')):
            if os.path.exists(f):
                m = trimesh.load(f, force='mesh', process=False)
                items.append(dict(V=np.asarray(m.vertices, np.float32), F=np.asarray(m.faces, np.int32), col=np.full((len(m.vertices), 3), 0.7, np.float32)))
    if items is not None:                       # (a run stopped before the post-process has no final row)
        D = RR.Draw(items)
        rows.append(('최종\n(후처리 후)', [D.image(c, fov, grey=True).resize((T, T)) for c in cams]))
    font = label_font(20)
    W = 130 + len(cams) * (T + 6)
    sheet = Image.new('RGB', (W, 50 + len(rows) * (T + 34)), (22, 22, 24))
    d = ImageDraw.Draw(sheet)
    d.text((10, 10), title, font=font, fill='white')
    y = 50
    for lab, ims in rows:
        d.multiline_text((10, y + T // 2 - 20), lab, font=font, fill=(255, 216, 74))
        for k, im in enumerate(ims):
            sheet.paste(im, (130 + k * (T + 6), y))
            if lab == '입력' or k >= len(frames):
                pass
        y += T + 4
        for k in range(len(cams)):
            if lab == rows[0][0] and k >= len(ims):
                continue
            d.text((130 + k * (T + 6) + 6, y), labels[k] if k < len(labels) else '', font=label_font(15), fill=(200, 200, 200))
        y += 30
    sheet.save(out)
    print(f'[review_stages] → {out}', flush=True)


if __name__ == '__main__':
    main()
