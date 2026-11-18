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
