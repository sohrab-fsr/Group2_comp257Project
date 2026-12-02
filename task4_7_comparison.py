"""
Section 4.7 - Comparison: K-Means (Task 3) vs Hierarchical Ward (Task 4)
Both methods use the SAME PCA-50 features, the SAME splits and are scored with the SAME metrics.
Re-uses the data pipeline of task4_hierarchical_clustering.py (everything before the tuning step).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).parent
# run the shared pipeline part (load -> split -> scale -> PCA-50 -> helper functions)
src = (HERE / "task4_hierarchical_clustering.py").read_text(encoding="utf8")
src = src.split("# ---------- 5a. tuning")[0]
__file__ = str(HERE / "task4_hierarchical_clustering.py")
exec(src)

splits = [("train", Z_tr, y_tr), ("validation", Z_va, y_va), ("test", Z_te, y_te)]


def split_count(true, pred):
    """How many people have their photos spread over more than one cluster."""
    ct = pd.crosstab(pred, true)
    return int((ct > 0).sum(axis=0).gt(1).sum())


rows, labels_store = [], {}
configs = [("K-Means", 20), ("K-Means", 23), ("Ward hierarchical", 20), ("Ward hierarchical", 23)]
for method, k in configs:
    if method == "K-Means":
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z_tr)   # same as Task 3
        get = lambda Z, km=km: km.predict(Z)
    else:
        get = lambda Z, k=k: AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
    for name, Z, t in splits:
        p = get(Z)
        labels_store[(method, k, name)] = p
        rows.append({"Method": method, "k": k, "Split": name, **evaluate(Z, t, p),
                     "Clusters used": len(set(p)), "People split over >1 cluster": split_count(t, p)})
res = pd.DataFrame(rows)
res.to_csv(HERE / "task4_7_comparison.csv", index=False)
print(res.round(3).to_string(index=False))

# agreement between the two methods themselves (train, k=20)
agree = adjusted_rand_score(labels_store[("K-Means", 20, "train")],
                            labels_store[("Ward hierarchical", 20, "train")])
print("ARI between K-Means and Ward partitions (train, k=20):", round(agree, 3))
pd.Series({"ARI_between_methods_train_k20": agree}).to_csv(HERE / "task4_7_agreement.csv")

# figure: grouped bars, k=20, all three splits
sub = res[res.k == 20]
metrics = ["ARI", "NMI", "Purity", "Silhouette"]
fig, ax = plt.subplots(1, 4, figsize=(16, 4))
w = 0.38
for a, m in zip(ax, metrics):
    for i, meth in enumerate(["K-Means", "Ward hierarchical"]):
        d = sub[sub.Method == meth]
        a.bar(np.arange(3) + (i - .5) * w, d[m], w, label=meth)
    a.set_xticks(range(3))
    a.set_xticklabels(["train", "validation", "test"])
    a.set_title(m)
    a.grid(axis="y", alpha=.25)
ax[0].legend(fontsize=8)
fig.suptitle("Figure 4.9 - K-Means vs Ward hierarchical, both with k = 20 on PCA-50")
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig4_9_method_comparison.png", dpi=150)
plt.close(fig)

# figure: same 2D view coloured by each method (train, k=20)
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
for a, meth in zip(ax, ["K-Means", "Ward hierarchical"]):
    a.scatter(Z_tr[:, 0], Z_tr[:, 1], c=labels_store[(meth, 20, "train")], cmap="tab20", s=22)
    a.set_title(meth)
    a.set_xlabel("PCA component 1")
    a.set_ylabel("PCA component 2")
    a.grid(alpha=.2)
fig.suptitle("Figure 4.10 - Same 2D view, coloured by each method's clusters (training set, k = 20)")
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig4_10_two_methods_2d.png", dpi=150)
plt.close(fig)
