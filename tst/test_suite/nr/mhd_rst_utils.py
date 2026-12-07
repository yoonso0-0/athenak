"""
Readers and mirror-symmetry checks for AthenaK MHD restart files.

Restart files hold the conserved variables (u0) and the face-centered magnetic field
(b0) of every MeshBlock in double precision, ghost zones included, so they can be
compared bit for bit, which the single-precision .bin dumps cannot.

The file is the input-file text up to <par_end>, the Mesh header (nmb_total,
root_level, ...), the LogicalLocation (lx1, lx2, lx3, level) and cost of every
MeshBlock, a size_t record size, then one record per MeshBlock in gid order:
u0[nmhd][n3][n2][n1], b0.x1f[n3][n2][n1+1], b0.x2f[n3][n2+1][n1], b0.x3f[n3+1][n2][n1].
Only files without hydro, radiation, forcing or z4c data are supported.
"""

import struct

import numpy as np

CONS_NAMES = ["dens", "mom1", "mom2", "mom3", "etot"]


def read_mhd_rst(filename, nmhd=5):
    """Read an MHD-only restart file into a dict with one entry per MeshBlock."""
    with open(filename, "rb") as fp:
        raw = fp.read()
    end = raw.find(b"<par_end>")
    assert end >= 0, f"{filename}: no <par_end> in header"
    par, block = {}, None
    for line in raw[:end].decode().splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("<"):
            block = line.strip("<>")
        elif "=" in line:
            key, val = (s.strip() for s in line.split("=", 1))
            par[(block, key)] = val
    ng = int(par[("mesh", "nghost")])
    nx = [int(par[("meshblock", f"nx{d}")]) for d in (1, 2, 3)]
    mesh_nx = [int(par[("mesh", f"nx{d}")]) for d in (1, 2, 3)]
    n1, n2, n3 = [n + 2*ng if n > 1 else 1 for n in nx]
    sizes = [nmhd*n3*n2*n1, n3*n2*(n1+1), n3*(n2+1)*n1, (n3+1)*n2*n1]
    rec = 8*sum(sizes)

    q = end + len(b"<par_end>\n")
    nmb, root_level = struct.unpack("<ii", raw[q:q+8])
    data_start = len(raw) - nmb*rec
    assert struct.unpack("<Q", raw[data_start-8:data_start])[0] == rec, (
        f"{filename}: record size mismatch (only MHD-only restarts are supported)")
    lloc0 = data_start - 8 - 20*nmb   # LogicalLocation (16 bytes) + cost (4) per MB
    lloc = np.frombuffer(raw[lloc0:lloc0+16*nmb], dtype="<i4").reshape(nmb, 4)
    time = struct.unpack("<d", raw[lloc0-20:lloc0-12])[0]

    data = np.frombuffer(raw[data_start:], dtype="<f8").reshape(nmb, rec//8)
    shapes = [(nmhd, n3, n2, n1), (n3, n2, n1+1), (n3, n2+1, n1), (n3+1, n2, n1)]
    blocks = []
    for g in range(nmb):
        arrays, o = [], 0
        for size, shape in zip(sizes, shapes):
            arrays.append(data[g, o:o+size].reshape(shape))
            o += size
        blocks.append({"lloc": tuple(int(x) for x in lloc[g]), "u": arrays[0],
                       "b": arrays[1:]})
    return {"time": time, "ng": ng, "nx": nx, "mesh_nx": mesh_nx,
            "root_level": root_level, "blocks": blocks}


def active(rst, a, face=None):
    """Active zone of a cell-centered array (..., n3, n2, n1), or of the face-centered
    array of component face (0, 1, 2), which has one more face along that axis."""
    sl = []
    for ax in (2, 1, 0):
        lo = rst["ng"] if rst["nx"][ax] > 1 else 0
        sl.append(slice(lo, lo + rst["nx"][ax] + (1 if face == ax else 0)))
    return a[(Ellipsis,) + tuple(sl)]


def mirror_asymmetry(rst, axis, parity):
    """Largest |q - P q| over all MeshBlocks for the reflection across x_{axis+1} = 0 (the
    domain must be symmetric about it). parity is 'polar' (the normal B component flips)
    or 'pseudo' (the tangential components flip). Returns {variable: max difference}."""
    by_loc = {b["lloc"]: b for b in rst["blocks"]}
    nroot = rst["mesh_nx"][axis]//rst["nx"][axis]
    arr_ax = 2 - axis   # array axis order is (k, j, i)
    worst = {}
    for blk in rst["blocks"]:
        loc = list(blk["lloc"])
        loc[axis] = nroot*2**(loc[3] - rst["root_level"]) - 1 - loc[axis]
        mir = by_loc.get(tuple(loc))
        assert mir is not None, f"mesh is not mirror symmetric at {blk['lloc']}"
        u = active(rst, blk["u"])
        um = np.flip(active(rst, mir["u"]), axis=1 + arr_ax)
        for n, name in enumerate(CONS_NAMES):
            sign = -1.0 if n == 1 + axis else 1.0
            worst[name] = max(worst.get(name, 0.0), np.abs(u[n] - sign*um[n]).max())
        for c in range(3):
            b = active(rst, blk["b"][c], c)
            bm = np.flip(active(rst, mir["b"][c], c), axis=arr_ax)
            flip = (c == axis) if parity == "polar" else (c != axis)
            sign = -1.0 if flip else 1.0
            name = f"b{c+1}f"
            worst[name] = max(worst.get(name, 0.0), np.abs(b - sign*bm).max())
    return worst


def block_origin(rst, blk, xmin, length):
    """(physical level, x1min, x2min, x3min) of a MeshBlock, for matching MeshBlocks of
    runs on different domains; xmin and length describe the mesh."""
    level = blk["lloc"][3] - rst["root_level"]
    origin = []
    for ax in range(3):
        width = length[ax]/(rst["mesh_nx"][ax]//rst["nx"][ax])/2**level
        origin.append(round(xmin[ax] + blk["lloc"][ax]*width, 12))
    return (level,) + tuple(origin)


def max_difference(rst_a, rst_b, mesh_a, mesh_b):
    """Largest difference over the MeshBlocks of rst_b, each compared with the MeshBlock
    of rst_a at the same position; mesh_a/b are (xmin, length) of the two meshes."""
    by_pos = {block_origin(rst_a, b, *mesh_a): b for b in rst_a["blocks"]}
    worst = {}
    for blk in rst_b["blocks"]:
        other = by_pos[block_origin(rst_b, blk, *mesh_b)]
        u, uo = active(rst_b, blk["u"]), active(rst_a, other["u"])
        for n, name in enumerate(CONS_NAMES):
            worst[name] = max(worst.get(name, 0.0), np.abs(u[n] - uo[n]).max())
        for c in range(3):
            b, bo = active(rst_b, blk["b"][c], c), active(rst_a, other["b"][c], c)
            name = f"b{c+1}f"
            worst[name] = max(worst.get(name, 0.0), np.abs(b - bo).max())
    return worst
