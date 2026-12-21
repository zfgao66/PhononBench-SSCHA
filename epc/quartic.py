"""Optional fourth-vertex sensitivity in two-phonon momentum sectors.
The residual-force product is that of python-sscha get_v4. The Hermite
control variate also removes its contractions with linear residual forces.
This diagnostic is applied only to 2x2x2 meshes or a single Gamma point.
"""

import itertools

import numpy as np
from diagnose import assemble
from estimator import SCALE, coordinates, sym_matrices
from finterp import ROOT, sroot
from scipy.linalg import eigvalsh, solve
from threadpoolctl import threadpool_limits


def modes(s):
    Q, frac, U, w, qp, F = coordinates(s)
    rep = sym_matrices(s, Q, frac, U)
    assert all(np.max(abs(q[::2] + q[1::2])) < 1.0e-6 for q in qp)
    o = []
    f = []
    t = []
    for i, r in enumerate(rep):
        qrot = np.stack([qp[j][::2] @ M.T for j, M in r])
        rots = np.stack([F[j] @ M.T for j, M in r])
        o.append(((rots[:, ::2] - rots[:, 1::2]) / 2).reshape(-1, len(w[i])))
        f.append(((rots[:, ::2] + rots[:, 1::2]) / 2).reshape(-1, len(w[i])))
        t.append(qrot.reshape(-1, len(w[i])) * (2 * w[i]))
    ids = np.cumsum([0] + [len(x) for x in w])
    slices = [np.arange(i, j) for i, j in itertools.pairwise(ids)]
    return Q, U, slices, np.concatenate(w), np.hstack(t), np.hstack(o), np.hstack(f)


def four(s, target, check=None, store=False, mode_data=None, cubic_only=False):
    Q, U, ix, w, t, odd, even = modes(s) if mode_data is None else mode_data
    i = target
    ex = ix[i]
    n = len(t)
    lookup = {tuple(q): j for j, q in enumerate(Q)}
    pairs = []
    for j, a in enumerate(ix):
        k = lookup[tuple((Q[i] + Q[j]) % 2)]
        if j > k:
            continue
        b = ix[k]
        pairs.extend((x, y) for x in a for y in b if x <= y)
    a, b = np.array(pairs).T
    fac = np.sqrt(np.where(a == b, 1.0, 2.0) / (4 * w[a] * w[b] * (w[a] + w[b])))
    # r contains the residual forces. t is the precision times displacement.
    # Pair columns contain the square root of minus the static two-phonon kernel.
    p = len(pairs)
    len(w)
    T3 = np.zeros((len(ex), p))
    H = np.zeros((p, p))
    invC = np.diag(w * 2)
    for l in range(0, n, 1024):
        sl = slice(l, l + 1024)
        t1, t2 = t[sl, a], t[sl, b]
        R = (t1 * t2) * fac
        A = (odd[sl, a] * t2 + odd[sl, b] * t1) * (0.5 * fac)
        if not cubic_only:
            H += A.T @ R
        E = (even[sl, a] * t2 + even[sl, b] * t1) * fac
        T3 += even[sl][:, ex].T @ R + t[sl][:, ex].T @ E
    H = -(H + H.T) * (0.5 / n)
    u = even.mean(axis=0)
    T3 /= n
    T3 -= (
        u[ex, None] * invC[a, b]
        + u[None, a] * invC[np.ix_(ex, b)]
        + u[None, b] * invC[np.ix_(ex, a)]
    ) * fac
    L = -T3 * SCALE / 3.0
    trial = np.diag((w[ex] * SCALE) ** 2)
    bb = L @ L.T
    bubble = trial - bb
    if check is not None:
        np.testing.assert_allclose(
            bubble, U[i].T @ check @ U[i], atol=0.003, rtol=0.00002
        )
    result = {
        "bubble": U[i] @ bubble @ U[i].T,
        "dimension": p,
        "q": Q[i] / 2,
        "trial": U[i] @ trial @ U[i].T,
    }
    if store:
        result.update(
            L=L,
            H=H,
            pairs=pairs,
            omega=w[ex] * SCALE,
            omega2=(w[a] + w[b]) * SCALE,
            basis=U[i],
        )
    if cubic_only:
        return result
    # Gaussian derivative with all three contractions of the cubic score removed.
    M = odd.T @ t / n
    M = (M + M.T) / 2
    adj = np.outer(M[a, b], invC[a, b])
    adj = adj + adj.T
    d = M[np.ix_(a, a)] * invC[np.ix_(b, b)] + M[np.ix_(a, b)] * invC[np.ix_(b, a)]
    d += M[np.ix_(b, a)] * invC[np.ix_(a, b)] + M[np.ix_(b, b)] * invC[np.ix_(a, a)]
    adj += d
    adj *= np.outer(fac, fac) / 2
    for key, C in (("raw", H), ("hermite", H + adj)):
        # Stability of the inverted two-phonon denominator is tested explicitly.
        h = C + np.eye(p)
        emin = eigvalsh(h, subset_by_index=[0, 0], check_finite=False)[0]
        emax = eigvalsh(h, subset_by_index=[p - 1, p - 1], check_finite=False)[0]
        result[key + "_denom"] = [emin, emax]
        if emin > 0:
            corr = L @ solve(h, L.T, assume_a="pos", check_finite=False)
            result[key] = U[i] @ (trial - corr) @ U[i].T
            result[key + "_min"] = sroot(np.linalg.eigvalsh(trial - corr)[0])
        else:
            result[key] = np.full((len(U[i]), len(U[i])), np.nan)
            result[key + "_min"] = np.nan
    return result


def diagnostic(key, name, targets=None, base=ROOT, save=True, threads=3):
    d = base / "epc_v1" / name
    x = np.load(d / "forces.npz")
    samp = np.load(d / "samples.npz")
    mass = np.load(base / "analysis" / (key + "q2.npz"))["mass"]
    s = assemble(samp, x, mass)
    check = np.load(d / "stats.npz")
    if targets is None:
        _, j = np.unique(
            np.minimum(check["q"].sum(axis=1), 10)
            if key == "Sr300"
            else np.round(check["plug"].real.trace(axis1=-1, axis2=-2), 3),
            return_index=True,
        )
        targets = sorted(j)
    answers = []
    with threadpool_limits(limits=threads):
        work = modes(s)
        for i in targets:
            r = four(s, i, check=check["plug"][i], mode_data=work)
            answers.append(r)
            print(
                int(i),
                r["q"],
                r["dimension"],
                np.round(r["raw_denom"], 3),
                round(r["raw_min"], 3),
                np.round(r["hermite_denom"], 3),
                round(r["hermite_min"], 3),
                flush=True,
            )
    if save:
        data = {k: np.asarray([r[k] for r in answers]) for k in answers[0]}
        np.savez_compressed(d / "quartic.npz", **data)
    return answers
