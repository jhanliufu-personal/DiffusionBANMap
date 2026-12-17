"""Q1: is a weighted average of bank embeddings still on the image-embedding manifold?

A. Where do decoder outputs sit relative to the bank? classifier two-sample AUC and norm ratio (plotted),
   plus precision / density / nn-ratio (saved only) for ridge, bank posterior (mean & MAP), GMM posterior, kNN snap, rescaled ridge and
   the true targets, plus the bank-posterior's own weight diagnostics (ESS, support radius) per stimulus.
B. Synthetic convex mixtures, decoder-free: average the k nearest bank points of held-out real anchors
   (and midpoints of pairs at increasing neighbour rank). Plot on-manifold metrics vs the mixture's
   support radius, measured against an independent half of the bank. This gives the radius at which
   local convexity breaks, and part A's posterior radii are overlaid on it.
C. Cycle consistency through the diffusion model needs a checkpoint: see dbm_cycle.py.

python -m analysis.bank_geometry.q1_convexity [cls|meanpatch ...]
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.decoder_bench.common import OUT as BENCH, load_neural, load_target
from . import geometry as G
from .posterior import cv_bank_posterior

OUT = os.path.join(G.__file__.rsplit("/analysis/", 1)[0], "outputs", "bank_geometry")
FIG = os.path.join(OUT, "figs")
os.makedirs(FIG, exist_ok=True)

DECODERS = {
    "true targets": None,
    "ridge": "ridge",
    "ridge, per-dim rescale": "rescale_per_dim",
    "kNN snap": "snap_bank",
    "GMM-32 posterior": "bayes_gmm32_bank",
    "bank posterior (mean)": "bayes_bank_posterior",
    "bank posterior (MAP)": "bayes_bank_posterior_map",
}


def manifold_row(Q, R, Yref, rad, scale):
    auc = G.c2st_auc(Q, Yref) if Q is not Yref else {"linear": 0.5, "gbt": 0.5}
    mu = R.mean(0)
    return {
        "precision": G.precision(Q, R, rad=rad),
        "density": G.density(Q, R, rad=rad),
        "nn_ratio": G.nn_ratio(Q, R, Yref),
        "nn_units": float(np.median(G.nn_dist(Q, R)) / scale),
        "auc_lin": auc["linear"], "auc_gbt": auc["gbt"],
        "norm_ratio": float(np.median(np.linalg.norm(Q - mu, axis=1)) / np.median(np.linalg.norm(Yref - mu, axis=1))),
    }


def part_a(target, X, Y, bank):
    rad = G.knn_radius(bank, 5)
    scale = G.bank_scale(bank)
    rows = {}
    for name, f in DECODERS.items():
        Q = Y if f is None else np.load(f"{BENCH}/preds_{target}_{f}.npy").astype(np.float64)
        rows[name] = manifold_row(Q, bank, Y, rad, scale)
        print(f"[{target}] A {name:<26s}", {k: round(v, 3) for k, v in rows[name].items()}, flush=True)
    rows["_true_vs_bank_auc"] = G.c2st_auc(Y, bank)
    rows["_bank_scale"] = scale

    P, D, hp, _ = cv_bank_posterior(X, Y, [bank], diag=True)
    inm = G.in_manifold(P, bank, rad=rad)
    nnr = G.nn_dist(P, bank) / np.median(G.nn_dist(Y, bank))
    nrm = point_norm_ratio(P, Y, bank)
    np.savez(f"{OUT}/q1_{target}_posterior_diag.npz", ess=D["ess"], radius=D["radius"], wmax=D["wmax"],
             in_manifold=inm, nn_ratio=nnr, norm_ratio=nrm, pred=P)
    rows["_posterior"] = {
        "kappa": [h[0] for h in hp],
        "ess_median": float(np.median(D["ess"])), "ess_iqr": np.percentile(D["ess"], [25, 75]).tolist(),
        "radius_units_median": float(np.median(D["radius"]) / scale),
        "radius_units_iqr": (np.percentile(D["radius"], [25, 75]) / scale).tolist(),
        "wmax_median": float(np.median(D["wmax"])),
        "spearman_radius_vs_nnratio": float(_spearman(D["radius"], nnr)),
        "spearman_ess_vs_nnratio": float(_spearman(D["ess"], nnr)),
        "spearman_radius_vs_normratio": float(_spearman(D["radius"], nrm)),
    }
    print(f"[{target}] posterior diag", rows["_posterior"], flush=True)
    return rows, D, nrm, scale


def point_norm_ratio(P, Y, bank):
    """Per-prediction shrinkage: ||p - mu|| / median ||y - mu|| (mu = bank mean), as in manifold_row."""
    mu = bank.mean(0)
    return np.linalg.norm(P - mu, axis=1) / np.median(np.linalg.norm(Y - mu, axis=1))


def _spearman(a, b):
    from scipy.stats import spearmanr
    return spearmanr(a, b).correlation


def part_b(target, bank, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(bank))
    anchors = bank[perm[:2000]]
    A = bank[perm[2000:2000 + (len(bank) - 2000) // 2]]  # mixtures are built from A
    B = bank[perm[2000 + (len(bank) - 2000) // 2:]]       # and judged against B
    radB = G.knn_radius(B, 5)
    scale = G.bank_scale(bank)
    I, _ = G.knn(anchors, A, 1000)
    rows = []

    def add(kind, param, Q, support):
        r = manifold_row(Q, B, anchors, radB, scale)
        r.update(kind=kind, param=param, radius_units=float(np.median(support) / scale))
        rows.append(r)
        print(f"[{target}] B {kind:<6s} {param:>6}", {k: (round(v, 3) if isinstance(v, float) else v)
                                                      for k, v in r.items() if k not in ("kind", "param")}, flush=True)

    # real points from A, judged against B: the "real" reference row
    add("real", 1, A[rng.choice(len(A), 2000, replace=False)], np.zeros(2000))
    for k in (2, 3, 5, 10, 20, 50, 100, 300, 1000):
        C = A[I[:, :k]]  # [n, k, d]
        Q = C.mean(1)
        sup = np.sqrt(((C - Q[:, None]) ** 2).sum(-1).mean(1))
        add("kNN", k, Q, sup)
    for j in (1, 4, 16, 64, 256, 999):
        C = np.stack([A[I[:, 0]], A[I[:, j]]], 1)
        Q = C.mean(1)
        sup = np.linalg.norm(C[:, 0] - C[:, 1], axis=1) / 2
        add("pair", j + 1, Q, sup)
    ri = rng.integers(0, len(A), (2000, 2))
    C = A[ri]
    add("pair", "random", C.mean(1), np.linalg.norm(C[:, 0] - C[:, 1], axis=1) / 2)
    return rows


# The two manifold metrics reported in figures. Precision and NN-distance ratio are still computed
# (q1_results.json) but not plotted: averages fall into the dense interior, so both read "on-manifold"
# for any mixture of nearby points and are redundant with / less sensitive than these two.
METRICS = [("auc_gbt", "C2ST AUC vs real (0.5 = indistinguishable)"), ("norm_ratio", "norm ratio (1 = no shrinkage)")]


def plot(target, rows_b, D, nrm, scale):
    kn = [r for r in rows_b if r["kind"] == "kNN"]
    pr = [r for r in rows_b if r["kind"] == "pair"]
    real = [r for r in rows_b if r["kind"] == "real"][0]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, (key, lab) in zip(ax, METRICS):
        a.plot([r["radius_units"] for r in kn], [r[key] for r in kn], "o-", c="#222222", label="mean of k nearest")
        a.plot([r["radius_units"] for r in pr], [r[key] for r in pr], "s--", c="#222222", mfc="white", label="pair midpoint")
        a.axhline(real[key], color="k", lw=0.8, ls=":")
        a.plot([0], [real[key]], "*", c="#C0392B", ms=12, label="real points (radius 0)")
        a.set_xlim(left=-0.1)
        a.set_xlabel("support radius (bank NN units)")
        a.set_title(lab, fontsize=10)
    ax[0].legend(fontsize=7)
    fig.suptitle(f"Synthetic convex mixtures of bank embeddings ({target})")
    fig.tight_layout()
    fig.savefig(f"{FIG}/q1_mixture_curves_{target}.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].hist(np.log10(D["ess"]), 40, color="#555555")
    ax[0].set_xlabel("log10 effective # candidates (ESS)")
    ax[0].set_title("posterior concentration")
    ax[1].hist(D["radius"] / scale, 40, color="#555555")
    ax[1].set_xlabel("support radius (bank NN units)")
    ax[1].set_title("posterior spread")
    fig.suptitle(f"Bank-posterior weights, 500 out-of-fold predictions ({target})")
    fig.tight_layout()
    fig.savefig(f"{FIG}/q1_posterior_diag_{target}.png", dpi=130)
    plt.close(fig)


def plot_a(all_rows):
    targets = list(all_rows)
    names = ["true targets", "ridge", "bank posterior (mean)"]  # decoders shown in the figure (all are in the JSON)
    fig, ax = plt.subplots(1, 2, figsize=(11, 2.8))
    for a, (key, lab) in zip(ax, [("auc_gbt", "C2ST AUC vs true targets (0.5 = same)"),
                                  ("norm_ratio", "norm ratio vs true targets (1 = no shrinkage)")]):
        w = 0.38
        for i, t in enumerate(targets):
            a.barh(np.arange(len(names)) + i * w, [all_rows[t]["A"][n][key] for n in names], w, label=t, color={"meanpatch": "#333333", "cls": "#BBBBBB"}.get(t))
        a.set_yticks(np.arange(len(names)) + w / 2)
        a.set_yticklabels(names if a is ax[0] else [])
        a.set_title(lab, fontsize=10)
        a.invert_yaxis()
    ax[0].axvline(0.5, color="k", lw=0.8, ls=":")
    ax[1].axvline(1, color="k", lw=0.8, ls=":")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(f"{FIG}/q1_decoder_manifold.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    replot = "--replot" in sys.argv  # redraw the figures from q1_results.json + posterior_diag npz, no recompute
    targets = [a for a in sys.argv[1:] if not a.startswith("--")] or ["meanpatch", "cls"]
    res_path = f"{OUT}/q1_results.json"
    allr = json.load(open(res_path)) if os.path.exists(res_path) else {}
    if replot:
        for t in targets:
            Y, bank = load_target(t)
            D = dict(np.load(f"{OUT}/q1_{t}_posterior_diag.npz"))
            plot(t, allr[t]["B"], D, point_norm_ratio(D["pred"], Y, bank), G.bank_scale(bank))
        plot_a(allr)
        sys.exit()
    X, *_ = load_neural()
    for t in targets:
        Y, bank = load_target(t)
        rows_a, D, nrm, scale = part_a(t, X, Y, bank)
        rows_b = part_b(t, bank)
        plot(t, rows_b, D, nrm, scale)
        allr[t] = {"A": rows_a, "B": rows_b}
        json.dump(allr, open(res_path, "w"), indent=1)
    if all(t in allr for t in ("meanpatch", "cls")):
        plot_a(allr)
