"""Project mass-weighted electronic response without dividing by a phonon frequency.

All q on the uniform mesh enter once except Gamma.  The reported shares are
Cartesian trace fractions, never fractions of lambda or of a transition temperature.
"""

import re
from pathlib import Path

import numpy as np
from qeconvert import ROOT, RY
from report import write_rows
from scipy.constants import physical_constants

RY_MEV = physical_constants["Rydberg constant times hc in eV"][0] * 1e3


def printed(folder, key, parts, irrep, q_count, expected):
    # Independent of the Cartesian files, read signed squared frequencies and
    # linewidths for the representative of each star directly from QE.
    total = np.zeros((len(expected), 2))
    seen = set()
    nminus = 0
    nmodes = 0
    for part in parts:
        d = folder / ("e" + key + part["part"]) / "elph_dir"
        for i in part["q_indices"]:
            assert i not in seen
            seen.add(i)
            times = int((irrep == i).sum())
            if times == 0:
                continue
            text = (d / f"elph.inp_lambda.{i}").read_text(encoding="utf8")
            n = int(text.splitlines()[0].split()[-1])
            sq = np.fromstring(
                " ".join(text.split("Gaussian")[0].splitlines()[1:]), sep=" "
            )
            assert sq.size == n
            width = np.array(
                [float(s) for s in re.findall(r"Gaussian Broadening:\s*([\d.]+)", text)]
            )
            np.testing.assert_allclose(width, expected, rtol=0, atol=1.0e-7)
            gam = np.array(
                [float(a) for a in re.findall(r"gamma=\s*([0-9.*-]+)\s+GHz", text)]
            ).reshape(len(expected), n)
            nminus += int(np.count_nonzero(sq < 0)) * times
            nmodes += n * times
            total[:, 0] += gam.sum(1) * times
            total[:, 1] += gam[:, sq < 0].sum(1) * times
    assert len(irrep) == q_count and nmodes == q_count * n
    return total, nminus


def compute(e, key, tag, parts, folder):
    keep = np.linalg.norm(e["q"] - np.rint(e["q"]), axis=1) > 1.0e-7
    assert (~keep).sum() == 1
    D = e["D"][keep]
    G = e["G"][keep]
    mass = e["mass"]
    # QE uses Rydberg atomic units. H is the only light species in these cells.
    idx = np.repeat(np.isclose(mass, mass.min()), 3)
    assert np.count_nonzero(~idx) == 3
    ns = len(e["sm"])
    n = len(D)
    assert 3 * len(mass) == D.shape[-1]
    w2, V = np.linalg.eigh(D)
    P = V @ ((w2 < 0)[:, :, None] * V.conj().transpose(0, 2, 1))
    np.testing.assert_allclose(P @ P, P, atol=1.0e-10)
    t = np.diagonal(G, axis1=-1, axis2=-2)
    np.testing.assert_allclose(t.imag, 0, atol=1.0e-12)
    projected = np.einsum("qij,qsji->qs", P, G, optimize=True)
    np.testing.assert_allclose(projected.imag, 0, atol=1.0e-12)
    trace = t.real.sum(-1)
    htrace = t.real[:, :, idx].sum(-1)
    unstable = projected.real
    assert (
        trace.min() > 0
        and unstable.min() >= -1.0e-12
        and np.max(unstable - trace) < 1.0e-12
    )
    # Preserve each Cartesian on-site block including its directional dependence.
    # Only terms between two different atoms are suppressed, without changing the trace.
    block = np.kron(np.eye(len(mass)), np.ones((3, 3)))
    local = np.einsum("qij,qsji,ij->qs", P, G, block, optimize=True)
    np.testing.assert_allclose(local.imag, 0, atol=1.0e-12)
    site = local.real
    assert site.min() >= -1.0e-12 and np.max(site - trace) < 1.0e-12
    # Independent accumulation in modal and atomic indices. Cross terms are
    # signed and can in principle have either sign.
    B = G.reshape(len(G), ns, len(mass), 3, len(mass), 3)
    U = V.reshape(len(G), len(mass), 3, -1)
    pair = np.einsum("qaim,qsaibj,qbjm,qm->qsab", U.conj(), B, U, w2 < 0, optimize=True)
    np.testing.assert_allclose(pair.swapaxes(-1, -2).conj(), pair, atol=2.0e-11)
    np.testing.assert_allclose(pair.trace(axis1=-2, axis2=-1).real, site, atol=2.0e-11)
    np.testing.assert_allclose(pair.sum(axis=(-1, -2)).real, unstable, atol=2.0e-11)
    proj_diag = np.diagonal(P, axis1=-1, axis2=-2).real
    geometric = 100 * proj_diag[:, idx].mean()
    pH = 100 * proj_diag[:, idx].sum() / (w2 < 0).sum()
    onsite = 100 * site.sum(0) / trace.sum(0)
    # Species-isotropic reference retains each species' total trace at each q.
    iso = (
        100
        * sum(
            (proj_diag[:, b].mean(1)[:, None] * t.real[:, :, b].sum(2)).sum(0)
            for b in [idx, ~idx]
        )
        / trace.sum(0)
    )
    signed = w2 < 0
    summed = np.column_stack((trace.sum(0), unstable.sum(0)))
    widths = summed * (np.pi / 2) * RY * 1.0e3
    check, nminus = printed(folder, key, parts, e["iq"][keep], n, e["sm"])
    assert nminus == signed.sum()
    # Direct QE linewidths were printed to 0.01 GHz, the electronic matrices
    # to finite precision. Compare integrated responses also in each subspace.
    np.testing.assert_allclose(check, widths, rtol=5.0e-5, atol=0.05)
    exact = 100 * summed[:, 1] / summed[:, 0]
    from_qe = 100 * check[:, 1] / check[:, 0]
    q0 = parts[0]
    scale = RY_MEV * np.sqrt(summed[:, 0] / (2 * n * e["dos"]))
    rows = []
    for j in range(ns):
        rows.append(
            {
                "material": key,
                "mesh": tag,
                "q": q0["q"],
                "k": q0["k"],
                "dense": q0["dense"],
                "width_Ry": round(float(e["sm"][j]), 5),
                "q_nonzero": n,
                "q_negative": int(signed.any(1).sum()),
                "modes": int(signed.size),
                "harmonic_negative": nminus,
                "modes_negative_pct": 100 * nminus / signed.size,
                "trace_negative_pct": float(exact[j]),
                "printed_negative_pct": float(from_qe[j]),
                "trace_H_pct": float(100 * htrace[:, j].sum() / summed[j, 0]),
                "hydrogen_weight_negative_pct": float(pH),
                "hydrogen_geometric_pct": float(geometric),
                "trace_species_isotropic_pct": float(iso[j]),
                "trace_site_blocks_pct": float(onsite[j]),
                "trace_between_sites_pp": float(exact[j] - onsite[j]),
                "ratio_full_to_site": float(exact[j] / onsite[j]),
                "sqrt_I_meV": float(scale[j]),
                "sqrt_I_meV_full_weight": float(scale[j] * np.sqrt(n / (n + 1))),
                "dos_spin_Ry_inv": float(e["dos"][j]),
            }
        )
    return rows


def electronic_trace(key, sets, root=ROOT):
    rows = []
    for tag, parts in sets.items():
        with np.load(root / "analysis" / (key + tag + ".npz")) as e:
            rows.extend(compute(e, key, tag, parts, root / "jobs"))
    write_rows(Path(root) / "results" / key / "electronic_trace.csv", rows)
    return rows
