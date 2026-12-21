"""Zero-temperature bubble and Gaussian average on a mesh with q=-q mod G.
The supercell is explicitly Fourier transformed and cubic terms are grouped by
conserved crystal momentum. Permutation and space-group averages are applied.
"""

import numpy as np
import spglib
from ase.units import Bohr

SCALE = 109737.36034769034 * 0.0299792458
MA = 0.0010971597816586067


def sroot(v):
    return np.sign(v) * np.sqrt(abs(v))


from pathlib import Path


def coordinates(s):
    a = s["cell"]
    u = s["coords"] @ np.linalg.inv(a)
    e = s["superpos"] @ np.linalg.inv(a)
    Q = np.rint(2 * s["q"] @ a.T).astype(int) % 2
    d = e[:, None, :] - u[None, :, :]
    nl = np.linalg.norm(d - np.rint(d), axis=-1)
    ii = nl.argmin(axis=1)
    assert nl.min(axis=1).max() < 1.0e-4
    R = np.rint(d[np.arange(len(ii)), ii]).astype(int)
    assert np.all(s["z"][ii] == s["superz"])
    basis = []
    mr = np.repeat(np.sqrt(s["masses"] / MA), 3)
    w = []
    for q, h in zip(Q, s["aux"]):
        mat = h.real / np.outer(mr, mr)
        if not q.any():
            trans = np.linalg.qr(np.kron(mr[::3, None], np.eye(3)), mode="complete")[0][
                :, 3:
            ]
        else:
            trans = np.eye(len(mr))
        v, B = np.linalg.eigh(trans.T @ mat @ trans)
        assert v.min() > 1.0e-11
        w.append(np.sqrt(v))
        basis.append(trans @ B)
    Tr = []
    for q, U in zip(Q, basis):
        p = (1 - 2 * ((R @ q) % 2)) / np.sqrt(len(Q))
        Tr.append(np.kron(p[:, None] * np.eye(len(u))[ii], np.eye(3)) @ U)
    T = np.concatenate(Tr, axis=1)
    assert np.max(abs(T.T @ T - np.eye(T.shape[1]))) < 1.0e-6
    ms = mr.reshape(-1, 3)[ii].ravel()
    aQ = s["u"] * ms / Bohr
    fref = s["hforce"].reshape(aQ.shape) * Bohr / ms
    if not np.any(fref):
        fref = (-(aQ @ T) * np.concatenate(w) ** 2) @ T.T
    check = np.std(fref @ T + (aQ @ T) * np.concatenate(w) ** 2) / np.std(fref)
    if check > 1.0e-4:
        raise ValueError(("order", check))
    forces = s["forces"].reshape(aQ.shape) * Bohr / ms - fref
    qu = [aQ @ t for t in Tr]
    ft = [forces @ t for t in Tr]
    return Q, u, basis, w, qu, ft


def sym_matrices(s, Q, u, U):
    a = s["cell"]
    lookup = {tuple(q): i for i, q in enumerate(Q)}
    g = spglib.get_symmetry((a, u, s["z"]), symprec=1.0e-5)
    group = [[] for q in Q]
    for r, t in zip(g["rotations"], g["translations"]):
        if not all(tuple((r.T @ q2) % 2) in lookup for q2 in Q):
            continue
        x = u @ r.T + t
        dx = x[:, None] - u[None, :]
        nr = np.linalg.norm(dx - np.rint(dx), axis=2)
        assert nr.min(axis=1).max() < 1.0e-4
        ix = nr.argmin(axis=1)
        phase = np.rint(dx[np.arange(len(u)), ix]).astype(int)
        rc = a.T @ r @ np.linalg.inv(a.T)
        for i, q2 in enumerate(Q):
            j = lookup[tuple((r.T @ q2) % 2)]
            sg = 1 - 2 * ((phase @ q2) % 2)
            mat = np.kron((np.eye(len(ix))[ix] * sg[:, None]).T, rc)
            group[i].append((j, U[i].T @ mat @ U[j]))
    return group


def force_tensors(path, blocks=4, dtype=None, center=False, delete_block=False):
    import torch

    if dtype is None:
        dtype = torch.float64
    s = np.load(path) if isinstance(path, (Path, str)) else path
    Q, frac, U, w, q, f = coordinates(s)
    n = len(q[0])
    r = len(Q)
    rep = sym_matrices(s, Q, frac, U)
    if np.max(abs(q[0][0::2] + q[0][1::2])) < 1.0e-6:
        ix = np.arange(n).reshape(-1, 2)
    elif np.max(abs(q[0][: n // 2] + q[0][n // 2 :])) < 1.0e-6:
        ix = np.arange(n).reshape(2, -1).T
    else:
        raise ValueError("pairs")
    assert len(ix) % blocks == 0
    lookup = {tuple(x): i for i, x in enumerate(Q)}

    def tx(x):
        return torch.as_tensor(x, dtype=dtype, device="cpu")

    w = [tx(z) for z in w]
    src = {}
    for i in range(r):
        qi = tx(q[i][ix[:, 0]]) * (2 * w[i])
        fi = tx(f[i][ix].mean(1))
        if center:
            bs = len(fi) // blocks
            assert bs > 1
            b = fi.reshape(blocks, bs, -1)
            fi = ((b - b.mean(dim=1, keepdim=True)) * bs / (bs - 1)).flatten(0, 1)
        odd = tx((f[i][ix[:, 0]] - f[i][ix[:, 1]]) / 2)
        src[i] = (qi, fi, odd)
    G = len(rep[0])
    lookupg = []
    for i in range(r):
        rots = tx(np.array([a[1] for a in rep[i]]))
        ids = [a[0] for a in rep[i]]
        lookupg.append(
            tuple(
                torch.bmm(torch.stack([src[j][b] for j in ids]), rots.transpose(1, 2))
                for b in range(3)
            )
        )
    n0 = len(ix)
    out = []
    for i in range(r):
        qi, fi, odd = lookupg[i]
        d0 = torch.diag((w[i] * SCALE) ** 2)
        r2 = -(odd.transpose(1, 2) @ qi).mean(0) / n0 * SCALE**2
        avg = d0 + (r2 + r2.T) * 0.5
        pi = torch.zeros_like(d0)
        bk = torch.zeros((blocks, len(w[i]), len(w[i])), dtype=dtype, device="cpu")
        if delete_block:
            others = torch.zeros_like(bk)
        for j in range(r):
            k = lookup[tuple((Q[i] + Q[j]) % 2)]
            if k < j:
                continue
            qj, fj, _ = lookupg[j]
            qk, fk, _ = lookupg[k]

            def t3(fa, qb, qc, b, c):
                na, nb, nc = fa.shape[-1], qb.shape[-1], qc.shape[-1]
                f0 = (
                    fa.reshape(G, blocks, -1, na)
                    .transpose(0, 1)
                    .reshape(blocks, -1, na)
                )
                b0 = (
                    qb.reshape(G, blocks, -1, nb)
                    .transpose(0, 1)
                    .reshape(blocks, -1, nb)
                )
                c0 = (
                    qc.reshape(G, blocks, -1, nc)
                    .transpose(0, 1)
                    .reshape(blocks, -1, nc)
                )
                result = 0.0
                for ii in range(0, len(f0[0]), 256):
                    sl = slice(ii, ii + 256)
                    g0 = b0[:, sl, :, None] * c0[:, sl, None, :]
                    result = result + f0[:, sl].transpose(1, 2) @ g0.flatten(2)
                result = -result.view(blocks, na, nb, nc) / len(f0[0])
                if b == c:
                    result += f0.mean(1)[:, :, None, None] * torch.diag(2 * w[b])
                return result

            T = t3(fi, qj, qk, j, k)
            T += t3(fj, qi, qk, i, k).transpose(1, 2)
            T += t3(fk, qi, qj, i, j).permute(0, 2, 3, 1)
            T *= (
                SCALE
                / 3
                / torch.sqrt(
                    4 * w[j][:, None] * w[k][None, :] * (w[j][:, None] + w[k][None, :])
                )
            )
            z = T.flatten(2)
            factor = 1 if j == k else 2
            y = z.mean(0)
            pi += factor * y @ y.T
            bk += factor * z @ z.transpose(1, 2)
            if delete_block:
                yz = z.sum(0) - z
                others += factor * yz @ yz.transpose(-2, -1)
        raw = d0 - pi
        cross = raw + (bk.mean(0) - pi) / (blocks - 1)
        to_np = lambda x: x.cpu().numpy()
        out.append(
            {
                "q": Q[i] / 2,
                "U": U[i],
                "trial": to_np(d0),
                "avg": to_np(avg),
                "plug": to_np(raw),
                "cross": to_np(cross),
                "bblocks": to_np(bk),
            }
        )
        if delete_block:
            other_ordinary = d0 - others / (blocks - 1) ** 2
            other_cross = d0 - (others - bk.sum(0) + bk) / ((blocks - 1) * (blocks - 2))
            out[-1]["jack"] = to_np(torch.stack([other_ordinary, other_cross]))
            # Residual between the trial and sample-mean force constants.
            bs = n0 // blocks
            ob = odd.reshape(G, blocks, bs, -1)
            qb = qi.reshape(G, blocks, bs, -1)
            dv = -torch.einsum("gbni,gbnj->bij", ob, qb) * SCALE**2 / (G * bs)
            dv = 0.5 * (dv + dv.transpose(1, 2))
            out[-1]["avgblocks"] = to_np(dv + d0)
            np.testing.assert_allclose(
                out[-1]["avgblocks"].mean(axis=0), to_np(avg), atol=1.0e-7
            )
            out[-1]["deletion"] = to_np(
                torch.linalg.eigvalsh(torch.stack([other_ordinary, other_cross]))[
                    :, :, 0
                ]
            )
    return out
