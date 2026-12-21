"""Read quantum ESPRESSO DFPT matrices and the Cartesian electronic response.
Always audit against the direct QE eigenvalues and band linewidths first.
"""

import json
import re
from pathlib import Path as P

import numpy as np
from scipy import constants as c

ROOT = P(__file__).resolve().parents[1] / "outputs" / "epc"
RY = c.physical_constants["Rydberg constant times c in Hz"][0] / 1.0e12
K = c.h * 1.0e12 / c.k


def blocks(text, n):
    qpat = r"Dynamical\s+Matrix in cartesian axes\s+q\s*=\s*\(\s*([-.E+0-9 ]+)\)"
    for m in re.finditer(qpat, text):
        q = np.fromstring(m.group(1), sep=" ")
        assert q.size == 3
        lines = text[m.end() :].strip().splitlines()[: 4 * n * n]
        data = np.fromstring(" ".join(lines), sep=" ")
        if len(data) != n * n * 20:
            data = np.array(
                [
                    float(x)
                    for i, row in enumerate(lines)
                    for x in (
                        row.split()
                        if i % 4 == 0
                        else [row[j : j + 14] for j in range(0, 84, 14)]
                    )
                ]
            )
        v = data.reshape(n, n, 20)
        assert np.array_equal(
            v[:, :, 0], np.repeat(np.arange(1, n + 1)[:, None], n, axis=1)
        ) and np.array_equal(v[:, :, 1], v[:, :, 0].T)
        v = (
            v[:, :, 2:]
            .reshape(n, n, 3, 3, 2)
            .transpose(0, 2, 1, 3, 4)
            .reshape(3 * n, 3 * n, 2)
        )
        a = v[:, :, 0] + 1j * v[:, :, 1]
        assert np.max(abs(a - a.conj().T)) < 2.0e-5, np.max(abs(a - a.conj().T))
        yield q, (a + a.conj().T) / 2


def dynfile(p):
    t = p.read_text()
    lines = t.splitlines()
    nt, n, ibrav = map(int, lines[2].split()[:3])
    assert ibrav == 0
    a = float(lines[2].split()[3])
    axes = np.array([list(map(float, v.split())) for v in lines[4:7]])
    masses = np.array([float(s.split()[-1]) for s in lines[7 : 7 + nt]])
    atoms = np.array([list(map(float, v.split())) for v in lines[7 + nt : 7 + nt + n]])
    return (
        a,
        axes,
        masses[atoms[:, 1].astype(int) - 1],
        atoms[:, 2:] @ np.linalg.inv(axes),
        list(blocks(t, n)),
    )


def gf(p, n):
    t = p.read_text()
    lines = t.splitlines()
    sm, ef, dos = map(float, lines[0].split())
    b = list(blocks(t, n))
    assert len(b) == int(lines[1])
    return sm, ef, dos, b


def diag(d):
    x, y = np.linalg.eigh(d)
    return np.sign(x) * np.sqrt(abs(x)), y


def qecheck(f, D, G, dos):
    t = f.read_text()
    n = len(D)
    w2raw = np.fromstring(
        t.split("Gaussian")[0].split("\n", 1)[1].replace("\n", " "), sep=" "
    )
    gamma = np.array(
        [
            float(x) if "*" not in x else np.nan
            for x in re.findall(r"gamma=\s*([0-9.*-]+)\s+GHz", t)
        ]
    ).reshape(-1, n)
    assert gamma.shape[0] == len(dos)
    x, y = np.linalg.eigh(D)
    err2 = np.max(abs(x - w2raw))
    gcalc = np.einsum("ia,sij,ja->sa", y.conj(), G, y).real * np.pi / 2 * RY * 1.0e3
    groups = np.split(np.arange(n), np.nonzero(np.diff(x) > 2.0e-8)[0] + 1)
    obs = np.array([gamma[:, k].sum(axis=1) for k in groups])
    exp = np.array([gcalc[:, k].sum(axis=1) for k in groups])
    rel = np.nanmax(abs(obs - exp) / np.maximum(abs(obs), 100))
    return [
        err2,
        rel,
        np.nanmax(abs(obs - exp)),
        np.isfinite(obs).sum(),
        len(obs) * len(dos),
    ]


def readset(key, grid, parts, extra="", folder=ROOT / "jobs"):
    raw = []
    info = []
    checks = []
    first = None
    seen = set()
    for name, indices in parts:
        top = folder / ("e" + key + name)
        meta = json.loads((top / "structure.json").read_text())
        m = meta["q"]
        assert m == grid
        order = np.asarray(
            meta.get("order_in_original_cell", np.arange(len(meta["chemical_symbols"])))
        )
        o = order.argsort()
        oo = (3 * o[:, None] + np.arange(3)).ravel()
        for iq in indices:
            assert iq not in seen
            seen.add(iq)
            a, axes, mass, frac, B = dynfile(top / ("hyd.dyn" + str(iq)))
            n = len(mass)
            q, fc = zip(*B)
            if first is None:
                first = (a, axes, mass[o], frac[o])
            for aa, bb in zip((a, axes, mass[o], frac[o]), first):
                np.testing.assert_allclose(aa, bb, atol=1e-7)
            elph = top / "elph_dir"
            sm = []
            dos = []
            G = []
            efs = []
            for l in range(51, 59):
                broad, ef, nu, dx = gf(elph / f"a2Fq2r.{l}.{iq}", n)
                gx, gb = zip(*dx)
                np.testing.assert_allclose(gx, q, atol=1e-7)
                G.append(gb)
                sm.append(broad)
                dos.append(nu)
                efs.append(ef)
            loc = (np.array(sm), np.array(dos), np.array(efs))
            if info:
                for aa, bb in zip(info[0], loc):
                    np.testing.assert_allclose(aa, bb, rtol=1.0e-6, atol=1e-7)
            info.append(loc)
            w = np.repeat(mass**-0.5, 3)
            D = np.asarray(fc) * np.outer(w, w)
            G = np.array(G) * np.outer(w, w)
            checks.append(qecheck(elph / f"elph.inp_lambda.{iq}", D[0], G[:, 0], dos))
            qs = np.array(q) @ axes.T
            assert np.max(abs(qs * grid - np.rint(qs * grid))) < 1.0e-6
            for j, z in enumerate(qs):
                raw.append(
                    (
                        iq,
                        np.rint(z * grid).astype(int) % grid,
                        D[j][oo][:, oo],
                        G[:, j][:, oo][:, :, oo],
                    )
                )
    assert len(raw) == grid**3 == len({tuple(i[1]) for i in raw})
    raw.sort(key=lambda z: tuple(z[1]))
    iq, qr, D, G = map(np.asarray, zip(*raw))
    a, axes, mass, frac = first
    chk = np.array(checks)
    print(key, grid, extra, "checks max", chk.max(axis=0).round(8))
    dst = ROOT / "analysis" / (key + "q" + str(grid) + extra + ".npz")
    np.savez_compressed(
        dst,
        alat=a,
        axes=axes,
        mass=mass,
        frac=frac,
        iq=iq,
        q=qr / grid,
        D=D,
        G=G,
        sm=sm,
        dos=dos,
        ef=efs,
        checks=chk,
    )
    return dst
