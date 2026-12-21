"""Redraw the three main-text figures and export the model checks and dispersions to CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "figures"
TEAL, RED, INK, GRID = "#076A82", "#B53E1F", "#202A35", "#D7DEE3"
G = r"$\Gamma$"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": INK,
        "mathtext.fontset": "dejavusans",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": "#7B8891",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "lines.linewidth": 1.9,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    }
)


def table(name):
    with (DATA / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, out, stem):
    for ext in ["png", "pdf"]:
        fig.savefig(
            out / (stem + "." + ext), dpi=200, bbox_inches="tight", pad_inches=0.13
        )
    plt.close(fig)


def panel(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=0.65)
    ax.axhline(0, color="#77858D", lw=0.85, zorder=1)


def cohort(name):
    file = DATA.parents[1] / "benchmark" / "index.csv"
    with file.open(encoding="utf8") as f:
        return [
            r
            for r in csv.DictReader(f)
            if r["subset"] == name and r["has_reference"] == "1"
        ]


def transitions():
    counts = np.zeros((2, 2), dtype=int)
    for row in cohort("external"):
        h = float(row["harm_THz"]) >= -0.10
        v = float(row["cross_THz"]) >= -0.10
        assert (int(h), int(v)) == (int(row["harmonic_pass"]), int(row["sscha_pass"]))
        counts[int(h), int(v)] += 1
    return counts


def motivation(out):
    records = table("LaH10_163GPa.csv")
    counts = transitions()
    assert counts.sum() == 191 and counts[0, 1] == 47
    np.savetxt(
        out / "fig1-counts.csv",
        counts,
        fmt="%d",
        delimiter=",",
        comments="",
        header="sscha_reject,sscha_pass",
    )
    fig, (ax, b) = plt.subplots(
        1, 2, figsize=(7.65, 3.58), gridspec_kw={"width_ratios": [0.98, 1.06]}
    )
    fig.subplots_adjust(wspace=0.16, bottom=0.22, top=0.815)
    ax.set_title(r"(a)  LaH$_{10}$, 163 GPa", fontsize=12)
    h = np.array([float(row["harmonic_THz"]) for row in records])
    v = np.array([float(row["sscha_ordinary_THz"]) for row in records])
    x = np.arange(3)
    panel(ax)
    ax.vlines(x, h, v, color="#98A6AE", lw=1.8)
    ax.scatter(x, h, s=48, marker="v", color=RED, zorder=3)
    ax.scatter(x, v, s=45, color=TEAL, zorder=3)
    for i, (j, k) in enumerate(zip(h, v)):
        ax.text(i, j - 1.2, f"{j:.2f}", ha="center", va="top", color=RED, fontsize=9.8)
        ax.text(
            i, k + 1.0, f"{k:.2f}", ha="center", va="bottom", color=TEAL, fontsize=9.8
        )
    ax.set(
        xticks=x,
        xticklabels=[G, "X", "L"],
        xlim=(-0.47, 2.47),
        ylim=(-20.0, 15.0),
        ylabel="Minimum (THz)",
    )
    ax.text(-0.015, -0.27, "▼ Harmonic", color=RED, transform=ax.transAxes)
    ax.text(0.56, -0.27, "● SSCHA", color=TEAL, transform=ax.transAxes)
    b.set_title(r"(b)  $AB_2$H$_{24}$ at $\Gamma$", fontsize=12)
    b.axis("off")
    b.text(0.663, 0.93, "SSCHA", ha="center", va="center", weight="bold")
    b.text(0.003, 0.76, "Harmonic", ha="left", va="center", weight="bold")
    for i, label in enumerate(("Reject", "Pass")):
        b.text(0.48 + 0.35 * i, 0.76, label, ha="center", va="center")
        b.text(0.265, 0.51 - 0.34 * i, label, ha="right", va="center")
        for j in range(2):
            main = i == 0 and j == 1
            b.add_patch(
                plt.Rectangle(
                    (0.31 + j * 0.35, 0.35 - 0.34 * i),
                    0.335,
                    0.32,
                    color=TEAL if main else "#E5EDF0",
                    ec="none",
                )
            )
            b.text(
                0.48 + 0.35 * j,
                0.51 - 0.34 * i,
                str(counts[i, j]),
                ha="center",
                va="center",
                weight="bold" if main else "normal",
                fontsize=16,
                color="white" if main else INK,
            )
    b.text(
        0.5,
        -0.20,
        f"{counts[0, 1]} of {counts[:, 1].sum()} missed ({100 * counts[0, 1] / counts[:, 1].sum():.1f}%)",
        ha="center",
        va="center",
        color=TEAL,
        weight="bold",
    )
    save(fig, out, "fig1-hydrides")


def dispersion(out):
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(11.7, 3.6), gridspec_kw={"width_ratios": [1, 1.17, 1.17]}
    )
    fig.subplots_adjust(wspace=0.31, bottom=0.23, top=0.783)
    a.set_title("(a)  Frequency errors", pad=11)
    a.set(
        xlim=(0, 6.55),
        ylim=(0, 6.55),
        xticks=[0, 2, 4, 6],
        yticks=[0, 2, 4, 6],
        xlabel="Harmonic MAE (THz)",
        ylabel="Model MAE (THz)",
    )
    a.set_axisbelow(True)
    a.grid(color=GRID, lw=0.6)
    a.plot([0, 6.5], [0, 6.5], ls="--", lw=1, c="#737F86")
    for subset, label, col, m in [
        ("external", G, TEAL, "o"),
        ("path", "Paths", RED, "^"),
    ]:
        r = cohort(subset)
        x, y = zip(*[(float(z["harm_mae_THz"]), float(z["mixed_mae_THz"])) for z in r])
        a.scatter(
            x,
            y,
            s=17,
            c=col,
            alpha=0.72,
            marker=m,
            edgecolors="none",
            label=f"{label} ({len(r)})",
        )
    a.legend(loc="upper left", borderaxespad=0.16, handletextpad=0.1, markerscale=1.3)
    idx = np.array([0, *[i for i in range(1, 147) if i % 21]])
    x = np.linspace(0, 7, len(idx))
    series = []
    for ax, key, title in (
        (b, "CaNap300_5M", r"(b)  CaNa$_2$H$_{24}$"),
        (c, "NaScp300_5M", r"(c)  NaSc$_2$H$_{24}$"),
    ):
        with np.load(DATA / (key + ".npz"), allow_pickle=False) as raw:
            q = raw["q"][idx]
            h, p, v = (raw[name][idx, 0] for name in ("harm", "mixed", "cross"))
        series.append(np.column_stack([h, p, v]))
        ax.set_title(title, pad=11)
        panel(ax, "x")
        ax.axhspan(-20, 0, color="#FCF2EF", zorder=-3)
        ax.plot(x, h, color=RED, label="Harmonic", lw=1.65)
        ax.plot(x, v, color=TEAL, lw=1.95, label="SSCHA")
        ax.plot(x, p, color=INK, ls=(0, (3.3, 1.8)), lw=1.42, label="Model")
        ax.set(
            xlim=(0, 7),
            ylim=(-20, 12),
            xticks=np.arange(8),
            xticklabels=[G, "M", "K", G, "A", "L", "H", "A"],
            yticks=[-20, -10, 0, 10],
        )
    b.set_ylabel("Minimum (THz)")
    b.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(1.13, -0.145),
        columnspacing=1.65,
        handlelength=2.5,
    )
    np.savetxt(
        out / "fig2-dispersion.csv",
        np.column_stack([x, q, *series]),
        fmt="%.14g",
        delimiter=",",
        comments="",
        header="segment_coordinate,qx,qy,qz,CaNa_harmonic_THz,CaNa_predicted_THz,CaNa_sscha_THz,NaSc_harmonic_THz,NaSc_predicted_THz,NaSc_sscha_THz",
    )
    save(fig, out, "fig2-dispersion")


def mode(out):
    energy = np.genfromtxt(DATA / "KYH19_energy.csv", delimiter=",", skip_header=1)
    path = np.genfromtxt(DATA / "KYH19_path.csv", delimiter=",", skip_header=1)
    kpoint = table("KYH19_K.csv")[0]
    x, h, p = path[:, 0], path[:, 4], path[:, 5]
    k = x[55]
    np.testing.assert_allclose(path[55, 1:4], [1 / 3, 1 / 3, 0])
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(11.9, 3.65), gridspec_kw={"width_ratios": [1.04, 1, 1.11]}
    )
    fig.subplots_adjust(bottom=0.24, wspace=0.36)
    for ax in (a, b):
        panel(ax)
    a.set_title(r"(a)  Frozen $K$ mode")
    a.plot(energy[:, 0], energy[:, 2], color=TEAL, label="Integrated force")
    a.scatter(
        energy[::3, 0],
        energy[::3, 1],
        facecolor="white",
        edgecolor=INK,
        s=20,
        zorder=3,
        label="Direct energy",
    )
    a.set(
        xlim=(-0.155, 0.155),
        ylim=(-2.85, 4.4),
        xticks=[-0.15, 0, 0.15],
        xlabel=r"Signed displacement ($\AA$)",
        ylabel="Energy (meV/cell)",
    )
    a.legend(loc="upper center", fontsize=9, handlelength=1.4, labelspacing=0.22)
    b.set_title("(b)  Lowest branch")
    b.axhspan(-8, 0, color="#FCF2EF", zorder=-2)
    b.plot(x, h, color=RED, ls="--", label="Harmonic")
    b.plot(x, p, color=TEAL, label="Predicted")
    b.scatter(
        [k, k],
        [float(kpoint["harmonic_THz"]), float(kpoint["sscha_cross_THz"])],
        s=54,
        c=[RED, INK],
        edgecolor="white",
        zorder=5,
    )
    b.set(
        xlim=(0, x[-1]),
        ylim=(-8, 8),
        xticks=[0, x[35], k, x[-1]],
        xticklabels=[G, "M", "K", G],
        ylabel="Frequency (THz)",
    )
    b.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        columnspacing=1.2,
        fontsize=9,
    )
    c.set_title("(c)  Displacements included")
    r = {t["setting"]: t for t in table("KYH19_width.csv")}
    show = ["bare", "only_metals", "only_K", "without_K", "only_H", "all_1000"]
    values = np.array([float(r[t]["mean"]) for t in show])
    err = np.array(
        [float(r[t]["upper"] or r[t]["mean"]) - float(r[t]["mean"]) for t in show]
    )
    y = np.arange(6)[::-1]
    c.set(
        yticks=[],
        ylim=(-0.49, 5.58),
        xlim=(-146, 508),
        xticks=[0, 200, 400],
        xlabel=r"Mean curvature (THz$^2$)",
    )
    c.spines.left.set_visible(False)
    c.axvline(0, color="#737F86", lw=0.95)
    c.hlines(y, 0, values, color=[RED, RED, TEAL, TEAL, TEAL, TEAL], lw=2)
    for j, v, e, lab in zip(
        y,
        values,
        err,
        ["Static", "Metals", r"$K$ only", r"All except $K$", "H only", "All modes"],
    ):
        col = TEAL if v > 0 else RED
        c.errorbar(
            v,
            j,
            xerr=e,
            fmt="o",
            ms=5.5,
            mfc=col,
            mec=col,
            color=col,
            capsize=3,
            lw=1.1,
        )
        c.text(-72 if v < 0 else -15, j, lab, ha="right", va="center", fontsize=9.3)
        c.text(
            max(v + e, 0) + 14,
            j,
            f"{v:.0f}",
            color=col,
            ha="left",
            va="center",
            fontsize=9.6,
        )
    save(fig, out, "fig3-KYH19")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/figures"))
    folder = parser.parse_args().out
    folder.mkdir(parents=True, exist_ok=True)
    for fn in (motivation, dispersion, mode):
        fn(folder)
    print("Saved figures 1–3 and the numerical dispersion to", folder)
