# examples/tutorial_6_topo.py
"""Tutorial 6 — topological conservation: 0-dim persistent homology (H0) + bottleneck distance.
Self-contained (synthetic). Run from the repo root:  python examples/tutorial_6_topo.py
"""
import os
import numpy as np, pandas as pd
import omnikit as ok
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_FIG, OUT_TAB = "docs/figures", "docs/tutorial_outputs"
os.makedirs(OUT_FIG, exist_ok=True); os.makedirs(OUT_TAB, exist_ok=True)
rng = np.random.default_rng(6)

# ---- two related point clouds (a shared manifold + independent noise) ----
n = 200
latent = rng.normal(0, 1, (n, 3))
A = latent + rng.normal(0, 0.2, (n, 3))          # "species A"
B = latent + rng.normal(0, 0.2, (n, 3))          # "species B" (same latent structure)
dA, dB = ok.h0_diagram(A), ok.h0_diagram(B)
bd = ok.bottleneck_h0(dA, dB)

# ---- null: unrelated random clouds -> bottleneck distribution ----
null = np.array([ok.bottleneck_h0(dA, ok.h0_diagram(rng.normal(0, 1, (n, 3)))) for _ in range(100)])
p = float((1 + np.sum(null <= bd)) / (1 + len(null)))        # smaller = more concordant

pd.DataFrame([{"cloud_A": "shared-manifold", "n_points": n, "h0_bars_A": len(dA), "h0_bars_B": len(dB),
               "entropy_A": round(ok.persistent_entropy(dA), 3),
               "entropy_B": round(ok.persistent_entropy(dB), 3),
               "bottleneck_AB": round(bd, 4), "null_mean": round(float(null.mean()), 4),
               "p_emp": p}]).to_csv(f"{OUT_TAB}/tutorial_6_topo.csv", index=False)
print(f"H0 bars: {len(dA)}/{len(dB)} | bottleneck(A,B) = {bd:.3f} | null mean = {null.mean():.3f} | p = {p:.3f}")

# ---- figure ----
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
ax[0].scatter(A[:, 0], A[:, 1], s=8, color="#1f77b4", label="cloud A")
ax[0].scatter(B[:, 0], B[:, 1], s=8, color="#d62728", label="cloud B")
ax[0].set_title("(a) two related point clouds"); ax[0].legend(fontsize=8); ax[0].grid(False)
ax[1].plot(np.zeros(len(dA)), dA, "o", ms=3, color="#1f77b4", label="A")
ax[1].plot(np.zeros(len(dB)), dB, "o", ms=3, color="#d62728", label="B")
ax[1].set_title("(b) H0 persistence diagrams"); ax[1].set_xlabel("birth"); ax[1].set_ylabel("death")
ax[1].legend(fontsize=8); ax[1].grid(False)
ax[2].hist(null, bins=20, color="#bbbbbb", label="unrelated clouds")
ax[2].axvline(bd, color="#c0392b", lw=2, label=f"observed ({bd:.2f})")
ax[2].set_title(f"(c) bottleneck null (p={p:.3f})"); ax[2].set_xlabel("bottleneck distance")
ax[2].legend(fontsize=8); ax[2].grid(False)
fig.suptitle("Tutorial 6 — topological conservation (H0 persistent homology + bottleneck)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{OUT_FIG}/tutorial_6.pdf")
fig.savefig(f"{OUT_FIG}/tutorial_6.png", dpi=300)
print("wrote docs/figures/tutorial_6.{pdf,png} + docs/tutorial_outputs/tutorial_6_topo.csv")
