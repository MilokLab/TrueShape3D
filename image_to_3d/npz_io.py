"""
The witnesses' .npz files written whole or not at all, and read back as done only when whole (11-18: a job stopped
while MapAnything saved left view01 half written and view02–04 missing; the next run took the folder as done and every
resume from integrate stopped on the same BadZipFile).
"""
import os
import zipfile

import numpy as np


def save_npz(path, **arrays):
    """np.savez_compressed to a side file, then renamed into place — a stop mid-write leaves no half file at path."""
    tmp = path + '.part'
    with open(tmp, 'wb') as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)


def npz_ok(path):
    """The file is there and its zip directory reads (it is written last, so a cut-off file fails here)."""
    try:
        with zipfile.ZipFile(path) as z:
            return bool(z.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def set_done(views_dir, out_dir, suffix='.npz'):
    """Every drawn view of views_dir/views.json has a whole <view><suffix> in out_dir."""
    import json
    real = json.load(open(os.path.join(views_dir, 'views.json')))['real']
    return all(npz_ok(os.path.join(out_dir, f[:-4] + suffix)) for f in real)


def pictures_id(views_dir):
    """A fingerprint of the drawn pictures of views_dir (views.json 'real': their names and their bytes) — what the
    depth witnesses and SAM 3 read. (11-26 user) a job run again reused both when their files were there, though a
    setting had placed the pictures otherwise (the front camera's angle, the boxes): their reading now carries this."""
    import hashlib
    import json
    h = hashlib.sha1()
    for f in json.load(open(os.path.join(views_dir, 'views.json')))['real']:
        h.update(f.encode() + b'\0')
        with open(os.path.join(views_dir, f), 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()[:20]


def fresh_dir(out_dir, views_dir, log=print):
    """out_dir kept only when it was made from these same pictures (out_dir/pictures.json) — otherwise emptied; then
    marked with them. Marked before the work: a run stopped part-way and resumed keeps what it finished.
    Returns True when an earlier reading was thrown away."""
    import json
    import shutil
    pid = pictures_id(views_dir)
    stamp = os.path.join(out_dir, 'pictures.json')
    try:
        old = json.load(open(stamp)).get('pictures')
    except (OSError, ValueError):
        old = None
    gone = False
    if os.path.isdir(out_dir) and os.listdir(out_dir) and old != pid:
        shutil.rmtree(out_dir)
        gone = True
        log(f'[make_asset] {os.path.basename(out_dir)}: made from other pictures (or unmarked) — made again')
    os.makedirs(out_dir, exist_ok=True)
    json.dump({'pictures': pid}, open(stamp, 'w'))
    return gone
