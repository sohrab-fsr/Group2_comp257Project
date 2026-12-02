"""
Task 4 - Clustering Technique 2: Hierarchical (Agglomerative) Clustering
COMP257 Group 2 - Cyrille Yannis Sonfack Ngoufack

Pipeline (re-uses Task 1 and Task 2 choices):
  1. Load umist_cropped.mat -> flatten each 112x92 image -> 10,304 pixels
  2. Stratified 70/15/15 split (random_state=42)
  3. MinMaxScaler fitted on TRAIN only
  4. PCA to 50 dimensions fitted on TRAIN only (Task 2 choice)
  5. Tune linkage + number of clusters, evaluate, plot.
Labels are NEVER used to fit the clustering; only to judge it afterwards.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (silhouette_score, adjusted_rand_score,
                             normalized_mutual_info_score)

SEED = 42
HERE = Path(__file__).parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

# ---------- 1. load ----------
data = loadmat(HERE / "umist_cropped.mat")
facedat, dirnames = data["facedat"], data["dirnames"]
rows, labels = [], []
for i, group in enumerate(facedat[0]):
    for j in range(group.shape[2]):
        rows.append(group[:, :, j].flatten())
        labels.append(str(dirnames[0, i].item()))
X = pd.DataFrame(rows)
y = pd.Series(labels, name="Label")

# ---------- 2-4. split, scale, PCA (same as Tasks 1-2) ----------
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30,
                                            random_state=SEED, stratify=y)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50,
                                          random_state=SEED, stratify=y_tmp)
scaler = MinMaxScaler().fit(X_tr)
# Same recipe as Task 2: fit 100 components, keep the first 50 (identical features for every task)
pca = PCA(n_components=100, svd_solver="randomized", random_state=SEED)
Z_tr = pca.fit_transform(scaler.transform(X_tr))[:, :50]
Z_va = pca.transform(scaler.transform(X_va))[:, :50]
Z_te = pca.transform(scaler.transform(X_te))[:, :50]
y_tr, y_va, y_te = y_tr.values, y_va.values, y_te.values
print("PCA-50 shapes:", Z_tr.shape, Z_va.shape, Z_te.shape)


def purity(true, pred):
    """Share of images that belong to the most common person in their cluster."""
    ct = pd.crosstab(pred, true)
    return ct.max(axis=1).sum() / ct.values.sum()


def evaluate(Z, true, pred):
    out = {"ARI": adjusted_rand_score(true, pred),
           "NMI": normalized_mutual_info_score(true, pred),
           "Purity": purity(true, pred)}
    out["Silhouette"] = silhouette_score(Z, pred) if len(set(pred)) > 1 else np.nan
    return out


# ---------- 5a. tuning on TRAIN: linkage x k ----------
linkages = ["ward", "complete", "average", "single"]
ks = list(range(2, 31))
tune = []
for link in linkages:
    for k in ks:
        pred = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(Z_tr)
        tune.append({"linkage": link, "k": k, **evaluate(Z_tr, y_tr, pred)})
tune = pd.DataFrame(tune)
tune.to_csv(HERE / "task4_tuning_results.csv", index=False)

# Unsupervised choice: best silhouette on train (labels not used for choosing).
best_link = tune.groupby("linkage")["Silhouette"].max().idxmax()
best_k_sil = int(tune[tune.linkage == best_link].sort_values("Silhouette").iloc[-1]["k"])
K_TRUE = 20  # 20 people in the dataset -> natural target
print("Best linkage by silhouette:", best_link, "| best k by silhouette:", best_k_sil)

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
for link in linkages:
    d = tune[tune.linkage == link]
    ax[0].plot(d.k, d.Silhouette, label=link)
    ax[1].plot(d.k, d.ARI, label=link)
    ax[2].plot(d.k, d.Purity, label=link)
for a, t in zip(ax, ["Silhouette (higher = tighter, better separated)",
                     "Adjusted Rand Index (1 = perfect match to people)",
                     "Purity"]):
    a.set_title(t, fontsize=10)
    a.set_xlabel("Number of clusters (k)")
    a.grid(alpha=.25)
    a.axvline(K_TRUE, color="gray", ls="--", lw=1)
ax[0].legend(title="linkage")
fig.suptitle("Figure 4.4 - Tuning linkage and k on the training set (dashed line = 20 people)")
fig.tight_layout()
fig.savefig(FIG / "fig4_4_tuning.png", dpi=150)
plt.close(fig)

# ---------- 5b. dendrogram (Ward, train) ----------
Lk = linkage(Z_tr, method="ward")
cut = Lk[-(K_TRUE - 1), 2]
fig = plt.figure(figsize=(12, 5))
dendrogram(Lk, truncate_mode="lastp", p=40, no_labels=True, color_threshold=cut)
plt.axhline(cut, color="red", ls="--", label="cut for 20 clusters")
plt.title("Figure 4.5 - Ward dendrogram (training set, last 40 merges)")
plt.ylabel("Merge distance")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "fig4_5_dendrogram.png", dpi=150)
plt.close(fig)

# ---------- 5c. final models: two settings, Ward k=20 as main ----------
settings = {"Ward, k=20 (one cluster per person)": ("ward", K_TRUE),
            "Average, k=20 (comparison linkage)": ("average", K_TRUE),
            f"{best_link}, k={best_k_sil} (silhouette-optimal, degenerate)": (best_link, best_k_sil)}
results, preds = [], {}
for name, (link, k) in settings.items():
    for split, Z, t in [("train", Z_tr, y_tr), ("validation", Z_va, y_va), ("test", Z_te, y_te)]:
        p = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(Z)
        preds[(name, split)] = p
        results.append({"setting": name, "split": split, **evaluate(Z, t, p)})
results = pd.DataFrame(results)
results.to_csv(HERE / "task4_final_results.csv", index=False)
print(results.round(3).to_string(index=False))

# ---------- 5d. 2D visualisation (first two PCA components), main setting ----------
main = list(settings)[0]
p_tr = preds[(main, "train")]
people = sorted(set(y_tr))
cmap = plt.get_cmap("tab20")
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
ax[0].scatter(Z_tr[:, 0], Z_tr[:, 1], c=p_tr, cmap="tab20", s=25)
ax[0].set_title("Coloured by CLUSTER found by the algorithm")
for i, pn in enumerate(people):
    m = y_tr == pn
    ax[1].scatter(Z_tr[m, 0], Z_tr[m, 1], color=cmap(i), s=25, label=pn)
ax[1].set_title("Coloured by TRUE PERSON (ground truth)")
ax[1].legend(ncol=2, fontsize=6, title="person")
for a in ax:
    a.set_xlabel("PCA component 1")
    a.set_ylabel("PCA component 2")
    a.grid(alpha=.2)
fig.suptitle("Figure 4.6 - Ward clustering, k=20 (training set, 2D view of the 50-D space)")
fig.tight_layout()
fig.savefig(FIG / "fig4_6_clusters_2d.png", dpi=150)
plt.close(fig)

# ---------- 5e. purity / composition (train, main setting) ----------
ct = pd.crosstab(pd.Series(p_tr, name="Cluster"), pd.Series(y_tr, name="Person"))
sizes = ct.sum(axis=1)
comp = pd.DataFrame({
    "Cluster": ct.index, "Size": sizes.values,
    "Dominant person": ct.idxmax(axis=1).values,
    "Images of that person": ct.max(axis=1).values,
    "Purity": (ct.max(axis=1) / sizes).round(3).values,
    "Persons mixed": (ct > 0).sum(axis=1).values})
comp.to_csv(HERE / "task4_cluster_composition.csv", index=False)
print(comp.to_string(index=False))
capture = (ct.max(axis=0) / ct.sum(axis=0)).round(3)
capture.to_csv(HERE / "task4_person_capture.csv")

fig, ax = plt.subplots(1, 2, figsize=(16, 6))
im = ax[0].imshow(ct.values, cmap="viridis", aspect="auto")
ax[0].set_xticks(range(len(ct.columns)))
ax[0].set_xticklabels(ct.columns, rotation=90)
ax[0].set_yticks(range(len(ct.index)))
ax[0].set_yticklabels(ct.index)
ax[0].set_xlabel("True person")
ax[0].set_ylabel("Cluster")
ax[0].set_title("Images per (cluster, person)")
fig.colorbar(im, ax=ax[0])
ax[1].bar(comp.Cluster.astype(str), comp.Purity)
ax[1].axhline(comp.Purity.mean(), color="red", ls="--", label=f"mean {comp.Purity.mean():.2f}")
ax[1].set_xlabel("Cluster")
ax[1].set_ylabel("Purity")
ax[1].set_ylim(0, 1.05)
ax[1].legend()
ax[1].set_title("Purity of each cluster")
fig.suptitle("Figure 4.7 - Cluster composition (Ward, k=20, training set)")
fig.tight_layout()
fig.savefig(FIG / "fig4_7_composition.png", dpi=150)
plt.close(fig)

# ---------- 5f. sample faces from three clusters ----------
Xtr_img = X_tr.values.reshape(-1, 112, 92)
order = comp.sort_values("Purity")
picks = [order.iloc[-1].Cluster, order.iloc[len(order) // 2].Cluster, order.iloc[0].Cluster]
fig, ax = plt.subplots(3, 8, figsize=(14, 6.5))
for r, c in enumerate(picks):
    idx = np.where(p_tr == c)[0][:8]
    for col in range(8):
        ax[r, col].axis("off")
        if col < len(idx):
            ax[r, col].imshow(Xtr_img[idx[col]], cmap="gray")
            ax[r, col].set_title(y_tr[idx[col]], fontsize=8)
    pur = comp.set_index("Cluster").Purity[c]
    ax[r, 0].text(-0.1, 0.5, f"cluster {c}\npurity {pur:.2f}",
                  transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=9)
fig.suptitle("Figure 4.8 - Faces in the purest, a middle and the least pure cluster (title = true person)")
fig.tight_layout()
fig.savefig(FIG / "fig4_8_sample_faces.png", dpi=150)
plt.close(fig)

# ---------- 5g. challenge demo: raw 10,304-D vs PCA-50 ----------
Xs_tr = scaler.transform(X_tr)
raw_pred = AgglomerativeClustering(n_clusters=K_TRUE, linkage="ward").fit_predict(Xs_tr)
cmp_ = pd.DataFrame([
    {"Input": "Raw pixels (10,304-D)", **evaluate(Xs_tr, y_tr, raw_pred)},
    {"Input": "PCA-50", **evaluate(Z_tr, y_tr, p_tr)}])
cmp_.to_csv(HERE / "task4_raw_vs_pca.csv", index=False)
print(cmp_.round(3).to_string(index=False))
print("Done. Figures in", FIG)
