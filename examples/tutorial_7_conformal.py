# examples/tutorial_7_conformal.py
"""Tutorial 7 — split & Mondrian conformal prediction: finite-sample coverage and set size.
Self-contained (synthetic). Run from the repo root:  python examples/tutorial_7_conformal.py

Acceptance: prints a coverage table, writes docs/tutorial_outputs/tutorial_7_coverage.csv and
docs/figures/tutorial_7.{pdf,png}; empirical coverage >= 1 - alpha for both methods.
"""
import os
import numpy as np, pandas as pd
import omnikit as ok
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_FIG, OUT_TAB = "docs/figures", "docs/tutorial_outputs"
os.makedirs(OUT_FIG, exist_ok=True); os.makedirs(OUT_TAB, exist_ok=True)
rng = np.random.default_rng(7)

# ---- synthetic 3-class probabilistic classifier: separated class centres ----
K, ncal, ntest = 3, 1500, 1500
centres = np.array([[2, 0], [0, 2], [-2, -1]], dtype=float)
COL = ["#1f77b4", "#d62728", "#2ca02c"]


def make(n):
    y = rng.integers(0, K, n)
    z = centres[y] + rng.normal(0, 0.7, (n, 2))
    d = -((z[:, None, :] - centres[None, :, :]) ** 2).sum(2) / 2.0     # softmax logits
    p = np.exp(d - d.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return y, p


ycal, pcal = make(ncal)
ytest, ptest = make(ntest)

alpha = 0.10
q = ok.conformal_quantile(ok.nonconformity(pcal, ycal), alpha)
sets_split = ok.prediction_sets(ptest, q)
qm = ok.mondrian_quantiles(pcal, ycal, alpha)
sets_mondrian = ok.prediction_sets(ptest, qm)

rows = [{"method": "split", "target": 1 - alpha, "coverage": round(ok.coverage(sets_split, ytest), 3),
         "avg_set_size": round(ok.avg_set_size(sets_split), 2), "q": round(q, 4)},
        {"method": "Mondrian", "target": 1 - alpha, "coverage": round(ok.coverage(sets_mondrian, ytest), 3),
         "avg_set_size": round(ok.avg_set_size(sets_mondrian), 2), "q": "per-class"}]
pd.DataFrame(rows).to_csv(f"{OUT_TAB}/tutorial_7_coverage.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))

# ---- figure ----
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
for c in range(K):
    ax[0].scatter(ptest[ytest == c, c], ytest[ytest == c] + rng.normal(0, 0.06, (ytest == c).sum()),
                  s=5, alpha=0.4, color=COL[c])
ax[0].set_title("(a) predicted p(true class)"); ax[0].set_xlabel("p(class)"); ax[0].set_ylabel("true class")
ax[0].grid(False)
ax[1].hist(sets_split.sum(1), bins=np.arange(-0.5, K + 1.5, 1), color="#7f9fc4", rwidth=0.8)
ax[1].set_title("(b) split-conformal set size"); ax[1].set_xlabel("set size"); ax[1].grid(False)
ax[2].bar(["split", "Mondrian"], [ok.coverage(sets_split, ytest), ok.coverage(sets_mondrian, ytest)],
          color=["#7f9fc4", "#c0392b"], width=0.5)
ax[2].axhline(1 - alpha, color="k", ls="--", lw=1, label=f"target {1-alpha:.0%}")
ax[2].set_ylim(0, 1.05); ax[2].set_ylabel("empirical coverage")
ax[2].set_title("(c) coverage vs target"); ax[2].legend(fontsize=8); ax[2].grid(False)
fig.suptitle("Tutorial 7 — split & Mondrian conformal prediction (finite-sample coverage)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{OUT_FIG}/tutorial_7.pdf")
fig.savefig(f"{OUT_FIG}/tutorial_7.png", dpi=300)
print("wrote docs/figures/tutorial_7.{pdf,png} + docs/tutorial_outputs/tutorial_7_coverage.csv")
