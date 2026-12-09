"""
Draw the thesis figures from the CSV/NPZ files written by experiments.py.

Usage (from backend/):  python make_figures.py [results_dir] [figures_dir]
Needs numpy, pandas, matplotlib, scikit-learn, pillow.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from PIL import Image
from sklearn.decomposition import PCA

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------- style
serif = [f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
         if any(f == x.name for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({
    "font.family": "serif", "font.serif": serif or ["DejaVu Serif"], "font.size": 10,
    "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#6b7280", "axes.linewidth": 0.8, "xtick.color": "#374151", "ytick.color": "#374151",
    "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})
INK, MUTED = "#111827", "#6b7280"
NAVY, ORANGE, TEAL, PURPLE = "#2B5797", "#C2570C", "#08907F", "#7E3FA6"   # validated categorical order
DET = {"clip_mmd": ("CLIP + MMD (quality gate)", NAVY, "o", "-"),
       "clip_ks": ("CLIP + KS test", ORANGE, "s", "--"),
       "pixel_mmd": ("Raw pixels + MMD", TEAL, "^", ":")}
CORR = {"blur": ("Gaussian blur", NAVY, "o"), "noise": ("Gaussian noise", ORANGE, "s"),
        "dark": ("Darkening", TEAL, "^"), "jpeg": ("JPEG compression", PURPLE, "D")}
W_FULL, W_HALF = 6.3, 3.1   # inches; text width of the TSI page is about 16.3 cm


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)
    print("saved", name)


e1 = pd.read_csv(os.path.join(RES, "e1_repeatability.csv"))
e2 = pd.read_csv(os.path.join(RES, "e2_corruptions.csv"))
e3 = pd.read_csv(os.path.join(RES, "e3_mixtures.csv"))
e4s = pd.read_csv(os.path.join(RES, "e4_summary.csv"))
e4c = pd.read_csv(os.path.join(RES, "e4_captions.csv"))
info = json.load(open(os.path.join(RES, "run_info.json")))
emb = np.load(os.path.join(RES, "embeddings.npz"))
SAMPLES = os.path.join(RES, "samples")

# ---------------------------------------------------------------- 1 p-values over 30 repeats (gate only)
g = e1[e1.detector == "clip_mmd"]
fig, ax = plt.subplots(figsize=(W_FULL, 2.2))
rng = np.random.default_rng(0)
rows = [("clean_vs_clean", "Clean COCO vs clean COCO", NAVY), ("clean_vs_xray", "Clean COCO vs chest X-rays", ORANGE)]
for y, (cond, label, col) in enumerate(rows):
    p = g[g.condition == cond].p_value.values
    ax.scatter(p, y + rng.uniform(-0.13, 0.13, len(p)), s=26, color=col, edgecolor="white", linewidth=0.7, zorder=3)
    k = int(g[g.condition == cond].drift.sum())
    ax.text(1.03, y, f"{k}/{len(p)} flagged", va="center", ha="left", fontsize=9, color=INK)
ax.axvline(0.05, color=INK, linewidth=1, linestyle="--")
ax.text(0.06, 1.42, "α = 0.05: runs left of the line are blocked", fontsize=8.5, color=INK, va="center")
ax.set_yticks([0, 1], [r[1] for r in rows])
ax.set_ylim(-0.5, 1.6)
ax.set_xlim(-0.02, 1.02)
ax.set_xlabel("MMD permutation p-value (30 random splits, 50 reference and 50 test images each)")
ax.grid(axis="y", visible=False)
save(fig, "fig_e1_pvalues")

# ---------------------------------------------------------------- 2 corruption detection, small multiples
fig, axes = plt.subplots(1, 4, figsize=(W_FULL, 2.3), sharey=True)
for ax, (kind, (title, _, _)) in zip(axes, CORR.items()):
    for det in ["pixel_mmd", "clip_ks", "clip_mmd"]:   # gate drawn last, on top
        lab, col, mk, ls = DET[det]
        dx = {"clip_mmd": -0.09, "clip_ks": 0.0, "pixel_mmd": 0.09}[det]
        d = e2[(e2.corruption == kind) & (e2.detector == det)].groupby("level").drift.mean()
        ax.plot(d.index + dx, d.values * 100, color=col, marker=mk, linestyle=ls, linewidth=1.6, markersize=5,
                markeredgecolor="white", markeredgewidth=0.6, label=lab, zorder=3 if det == "clip_mmd" else 2)
    ax.set_title(title, color=INK)
    ax.set_xticks([1, 2, 3], ["mild", "medium", "strong"], fontsize=8)
    ax.set_ylim(-5, 105)
axes[0].set_ylabel("Batches flagged (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.13))
fig.supxlabel("Corruption severity (10 random splits per point)", fontsize=9, y=-0.04)
save(fig, "fig_e2_corruptions")

# ---------------------------------------------------------------- 3 partial shift detection curve
fig, ax = plt.subplots(figsize=(W_FULL, 2.9))
for det in ["pixel_mmd", "clip_ks", "clip_mmd"]:
    lab, col, mk, ls = DET[det]
    d = e3[e3.detector == det].groupby("xray_fraction").drift.mean()
    ax.plot(d.index.values * 100, d.values * 100, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5,
            markeredgecolor="white", markeredgewidth=0.6, label=lab, zorder=3 if det == "clip_mmd" else 2)
h, l = ax.get_legend_handles_labels()
ax.legend(h[::-1], l[::-1], frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.18))
ax.axhline(5, color=MUTED, linewidth=0.8, linestyle="--")
ax.text(101, 7.5, "5 % expected false alarms at α = 0.05", fontsize=8, color=MUTED, ha="right")
ax.set_xticks([0, 5, 10, 20, 30, 50, 100])
ax.set_xlabel("Share of chest X-ray images in the 50-image test batch (%), 20 repeats per point")
ax.set_ylabel("Batches flagged (%)")
ax.set_ylim(-3, 105)
ax.set_xlim(-2, 102)
save(fig, "fig_e3_mixtures")

# ---------------------------------------------------------------- 4 caption hallucination under corruption
clean = e4s[e4s.condition == "clean"].iloc[0]
fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 2.7))
for ax, col_name, ylab in [(axes[0], "chair_s", "Captions with an invented object (%)"),
                           (axes[1], "hallucination_rate", "Hallucination rate, 1 − ROUGE-L (%)")]:
    for kind, (title, col, mk) in CORR.items():
        d = e4s[e4s.corruption == kind].sort_values("level")
        x = [0] + list(d.level)
        y = [clean[col_name] * 100] + list(d[col_name] * 100)
        ax.plot(x, y, color=col, marker=mk, linewidth=1.6, markersize=5, markeredgecolor="white",
                markeredgewidth=0.6, label=title)
    ax.set_xticks([0, 1, 2, 3], ["clean", "mild", "medium", "strong"], fontsize=8.5)
    ax.set_ylabel(ylab)
axes[0].set_ylim(0, 40)
axes[1].set_ylim(40, 60)
axes[0].set_title("(a) CHAIR-style object hallucination", color=INK)
axes[1].set_title("(b) ROUGE-L-based proxy used by the gate", color=INK)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.08))
fig.tight_layout()
save(fig, "fig_e4_captions")

# ---------------------------------------------------------------- 5 drift size vs hallucination
stat = e2[e2.detector == "clip_mmd"].groupby(["corruption", "level"]).statistic.median()
cs = e1[(e1.detector == "clip_mmd") & (e1.condition == "clean_vs_clean")].statistic.median()
fig, ax = plt.subplots(figsize=(W_FULL, 2.9))
ax.scatter([cs], [clean.chair_s * 100], s=46, color=INK, zorder=3)
ax.annotate("clean", (cs, clean.chair_s * 100), xytext=(6, -10), textcoords="offset points", fontsize=8.5)
for kind, (title, col, mk) in CORR.items():
    d = e4s[e4s.corruption == kind].sort_values("level")
    xs = [stat[(kind, l)] for l in d.level]
    ax.plot(xs, d.chair_s * 100, color=col, marker=mk, linewidth=1, markersize=6, markeredgecolor="white",
            markeredgewidth=0.6, label=title, alpha=0.95)
    short = {"blur": "blur", "noise": "noise", "dark": "darkening", "jpeg": "JPEG"}[kind]
    ax.annotate(f"{short}, strong", (xs[-1], d.chair_s.values[-1] * 100), xytext=(5, 2),
                textcoords="offset points", fontsize=8, color=col)
ax.set_xlabel("MMD² between reference and test batch (median of 10 splits)")
ax.set_ylabel("Captions with an invented object (%)")
ax.legend(frameon=False, loc="upper left")
save(fig, "fig_drift_vs_hallucination")

# ---------------------------------------------------------------- 6 embedding map (PCA)
clean_e = emb["clean"].astype(np.float32)
pca = PCA(n_components=2, random_state=0).fit(np.concatenate([clean_e, emb["xray"].astype(np.float32)]))
fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 2.9), sharex=True, sharey=True)
panels = [("xray", "(a) Clean COCO vs chest X-rays", "Chest X-ray (MedMNIST)", ORANGE),
          ("blur3", "(b) Clean COCO vs strongly blurred COCO", "Blurred COCO (strong)", ORANGE)]
for ax, (key, title, lab, col) in zip(axes, panels):
    a = pca.transform(clean_e)
    b = pca.transform(emb[key].astype(np.float32))
    ax.scatter(a[:, 0], a[:, 1], s=14, color=NAVY, alpha=0.85, edgecolor="white", linewidth=0.4, label="Clean COCO")
    ax.scatter(b[:, 0], b[:, 1], s=14, color=col, alpha=0.85, marker="s", edgecolor="white", linewidth=0.4, label=lab)
    ax.set_title(title, color=INK)
    ax.legend(frameon=False, loc="lower left", fontsize=8, handletextpad=0.2)
    ax.set_xlabel("Principal component 1")
axes[0].set_ylabel("Principal component 2")
fig.tight_layout()
save(fig, "fig_embedding_map")


# ---------------------------------------------------------------- 7 MMD permutation test, explained
def mmd2(x, y, sigma):
    z = np.concatenate([x, y])
    d2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    k = np.exp(-d2 / (2 * sigma ** 2))
    n = len(x)
    kxx, kyy, kxy = k[:n, :n], k[n:, n:], k[:n, n:]
    np.fill_diagonal(kxx, 0)
    np.fill_diagonal(kyy, 0)
    return kxx.sum() / (n * (n - 1)) + kyy.sum() / (n * (n - 1)) - 2 * kxy.mean()


def perm_test(x, y, n_perm=500, seed=0):
    z = np.concatenate([x, y])
    d = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
    sigma = np.median(d[np.triu_indices(len(z), 1)])
    obs = mmd2(x, y, sigma)
    r = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        p = r.permutation(len(z))
        null.append(mmd2(z[p[:len(x)]], z[p[len(x):]], sigma))
    null = np.array(null)
    return obs, null, (np.sum(null >= obs) + 1) / (n_perm + 1)


# representative clean split: the one whose p-value is closest to the median p of the 30 E1 runs
target = float(e1[(e1.detector == "clip_mmd") & (e1.condition == "clean_vs_clean")].p_value.median())
best = None
for seed in range(40):
    r = np.random.default_rng(seed).permutation(len(clean_e))
    _, _, pp = perm_test(clean_e[r[:50]], clean_e[r[50:]], n_perm=200, seed=seed)
    if best is None or abs(pp - target) < abs(best[1] - target):
        best = (seed, pp)
r = np.random.default_rng(best[0]).permutation(len(clean_e))
ref, tst = clean_e[r[:50]], clean_e[r[50:]]
xr = emb["xray"].astype(np.float32)[:50]
fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 2.5))
for ax, (y, title, col) in zip(axes, [(tst, "(a) Clean test batch", NAVY), (xr, "(b) Chest X-ray test batch", ORANGE)]):
    obs, null, p = perm_test(ref, y)
    ax.hist(null, bins=28, color="#cbd5e1", edgecolor="white", linewidth=0.5)
    thr = np.quantile(null, 0.95)
    ax.axvline(thr, color=INK, linestyle="--", linewidth=1)
    lo, hi = null.min(), null.max()
    span = hi - lo
    ptxt = f"p = {p:.2f}" if p >= 0.01 else "p < 0.01"
    if obs <= hi + span:
        ax.axvline(obs, color=col, linewidth=2.2)
        ax.text(0.02, 0.92, f"observed MMD²\n({ptxt})", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=col)
    else:   # far off the scale: arrow at the right edge
        ax.set_xlim(lo - 0.05 * span, hi + 0.9 * span)
        ax.annotate(f"observed MMD² = {obs:.3f}\n({obs / thr:.0f}× the threshold,\noff the scale, {ptxt})",
                    xy=(1.0, 0.45), xycoords="axes fraction", xytext=(0.98, 0.55), textcoords="axes fraction",
                    ha="right", fontsize=8.5, color=col,
                    arrowprops=dict(arrowstyle="-|>", color=col, linewidth=1.6))
    ax.text(0.98, 0.92, "dashed: 95th percentile", transform=ax.transAxes,
            ha="right", fontsize=8, color=INK)
    ax.set_title(title, color=INK)
    ax.set_xlabel("MMD² under random relabelling")
axes[0].set_ylabel("Number of permutations")
fig.tight_layout()
save(fig, "fig_mmd_permutation")
print("representative clean split seed", best)

# ---------------------------------------------------------------- 8 corruption grid of one image
fig, axes = plt.subplots(4, 4, figsize=(W_FULL, 5.2))
demo = Image.open(os.path.join(SAMPLES, "demo_clean.jpg"))
for i, (kind, (title, _, _)) in enumerate(CORR.items()):
    axes[i, 0].imshow(demo)
    axes[i, 0].set_ylabel(title, fontsize=9, color=INK)
    for lvl in (1, 2, 3):
        axes[i, lvl].imshow(Image.open(os.path.join(SAMPLES, f"demo_{kind}{lvl}.jpg")))
for j, t in enumerate(["original", "mild", "medium", "strong"]):
    axes[0, j].set_title(t, fontsize=9, color=INK)
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout(h_pad=0.3, w_pad=0.3)
save(fig, "fig_corruption_grid")

# ---------------------------------------------------------------- 9 sample images
fig, axes = plt.subplots(2, 8, figsize=(W_FULL, 1.75))
for j in range(8):
    axes[0, j].imshow(Image.open(os.path.join(SAMPLES, f"coco_{j}.jpg")))
    axes[1, j].imshow(Image.open(os.path.join(SAMPLES, f"xray_{j}.png")))
axes[0, 0].set_ylabel("COCO", fontsize=9)
axes[1, 0].set_ylabel("X-ray", fontsize=9)
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout(h_pad=0.2, w_pad=0.2)
save(fig, "fig_sample_images")

# ---------------------------------------------------------------- summary tables as CSV for the thesis
rows = []
for cond in ["clean_vs_clean", "clean_vs_xray"]:
    for det in DET:
        d = e1[(e1.condition == cond) & (e1.detector == det)]
        k, n = int(d.drift.sum()), len(d)
        lo, hi = wilson(k, n)
        rows.append(dict(condition=cond, detector=DET[det][0], flagged=k, runs=n, rate=round(k / n, 3),
                         ci_low=round(lo, 3), ci_high=round(hi, 3), median_p=round(d.p_value.median(), 4),
                         median_seconds=round(d.seconds.median(), 4)))
pd.DataFrame(rows).to_csv(os.path.join(FIG, "table_e1.csv"), index=False)
e2.pivot_table(index=["corruption", "level", "parameter"], columns="detector", values="drift").mul(100).round(0) \
    .to_csv(os.path.join(FIG, "table_e2.csv"))
e3.pivot_table(index="xray_fraction", columns="detector", values="drift").mul(100).round(0) \
    .to_csv(os.path.join(FIG, "table_e3.csv"))
print("done:", FIG)
