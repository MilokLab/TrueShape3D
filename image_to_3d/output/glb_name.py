"""The tool named in a glb's header (glTF `asset.generator`): this project, whichever library wrote the file.

(12-13 user) trimesh writes its own address there; the files the page hands out name TrueShape3D instead. Only the
name and the repository — no path, job, setting or machine. Re-exporting the model in another tool replaces it.

    python -m image_to_3d.output.glb_name <file.glb> ...
"""
import json
import os
import struct
import sys

NAME = 'TrueShape3D (https://github.com/MilokLab/TrueShape3D)'


def stamp(path, name=NAME):
    """Set the generator in a .glb's JSON chunk; the binary chunk is kept byte for byte. A file that is not a binary
    glTF is left alone (False)."""
    data = open(path, 'rb').read()
    if len(data) < 20 or data[:4] != b'glTF':
        return False
    jlen, jtype = struct.unpack_from('<I4s', data, 12)
    if jtype != b'JSON':
        return False
    tree = json.loads(data[20:20 + jlen])
    asset = tree.setdefault('asset', {'version': '2.0'})
    if asset.get('generator') == name:
        return True
    asset['generator'] = name
    js = json.dumps(tree, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)                      # the JSON chunk is padded with spaces to 4 bytes
    rest = data[20 + jlen:]
    tmp = path + '.name.tmp'
    with open(tmp, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, 20 + len(js) + len(rest)))
        f.write(struct.pack('<I4s', len(js), b'JSON'))
        f.write(js)
        f.write(rest)
    os.replace(tmp, path)
    return True


if __name__ == '__main__':
    for p in sys.argv[1:]:
        print(p, stamp(p))
