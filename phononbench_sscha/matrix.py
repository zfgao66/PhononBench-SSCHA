"""Matrix features and robust regression used by the frozen models."""

import numpy as np


def signroot(x):
    return np.sign(x) * np.sqrt(abs(x))


def freq(mat):
    return signroot(np.linalg.eigvalsh(mat))


def sym(mat):
    return (mat + mat.T) * 0.5


def clip(X, b=3.0):
    w, u = np.linalg.eigh(sym(X))
    return (u * (b * np.tanh(w / b))) @ u.T


def project(U, x):
    return sym(U.T @ x @ U)


def pair_id(a, b):
    return "-".join(sorted([a, b]))


def build_inputs(H, aux, A, B, U, z, p, v):
    n = len(H)
    identity = np.eye(n)
    S = np.sqrt(np.diag(aux) + 100.0)
    D = np.outer(S, S)
    Hm = project(U, np.diag(np.repeat(np.array(z) == 1, 3).astype(float)))
    # dimensionless features; filtering scalar eigenvalues commutes with a basis rotation
    P = (p - 225) / 75
    M = 1.0 if v == "5M" else -1.0
    static = [identity, H / D, (aux - H) / D, Hm, 100 * identity / D, 100 * Hm / D]
    dyn = [clip((A - aux) / D), clip(B / D)]
    omega = np.sqrt(np.diag(aux))
    W = np.diag(1 / (1 + (omega / 12.0) ** 2))
    features = {}
    features["static"] = np.stack(
        static + [x * P for x in static[:3]] + [x * M for x in static[:3]]
    )
    features["avg"] = np.concatenate(
        [features["static"], np.stack([dyn[0], M * dyn[0], sym(W @ dyn[0])])]
    )
    features["mixed"] = np.concatenate(
        [features["avg"], np.stack([dyn[1], M * dyn[1], sym(W @ dyn[1])])]
    )
    return features, D


def predict(row, model, W=None):
    if model == "harm":
        return row["H"]
    if model == "trial":
        return row["T"]
    if model == "direct":
        return row["A"] + row["B"]
    X = row["X"][model]
    return sym(row["H"] + np.einsum("ijk,i->jk", X, W) * row["D"])


def weighted_basis(row, typ):
    full = row["X"]["mixed"]
    X = row["X"][typ] if typ in ["avg", "mixed", "static"] else full
    return X


def fit(rows, typ="mixed", alpha=0.01, s=0.10):
    # Pseudo-Huber loss per material, regularized WLS.
    blocks = [weighted_basis(r, typ) for r in rows]
    y = np.array([np.linalg.norm(r["Y"]) ** 2 for r in rows])
    normal = np.stack([x.reshape(len(x), -1) @ x.reshape(len(x), -1).T for x in blocks])
    cross = np.stack(
        [x.reshape(len(x), -1) @ r["Y"].ravel() for r, x in zip(rows, blocks)]
    )
    coef = np.zeros(cross.shape[1])
    for i in range(50):
        err = y - 2 * cross @ coef + np.einsum("i,kij,j->k", coef, normal, coef)
        weights = 1 / np.sqrt(1.0 + np.maximum(err, 0) / (s * s * len(rows[0]["Y"])))
        weights /= weights.sum()
        M = np.einsum("k,kij->ij", weights, normal)
        v = weights @ cross
        z = np.linalg.solve(M + alpha * np.diag(np.maximum(M.diagonal(), 0.01)), v)
        if np.linalg.norm(z - coef) < 1e-7:
            break
        coef = z
    return z


def corrected(row, theta, k):
    if k in ("static", "mixed", "avg"):
        x = weighted_basis(row, k)
        M = np.einsum("ijk,i->jk", x, theta) * row["D"]
        return sym(row["H"] + M)
    return predict(row, k)
