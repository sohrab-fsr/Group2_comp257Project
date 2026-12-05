"""COMP257 Group 2, Task 5 — Enoch Ohazurike.

Run with Python 3.9+ from any directory. Dependencies are in task5_requirements.txt.
    python task5_neural_network.py
    python task5_neural_network.py --evaluate-saved

The first command trains, selects and saves the classifier, then evaluates it.
The second reproduces the evaluation using the trusted, locally saved checkpoint.
"""

import argparse
import copy
import hashlib
import json
from itertools import product
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import torch
from scipy.io import loadmat
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SEED = 42
COMPONENTS = 50
CENTERS = 23  # Selected by validation silhouette in the team's Task 3 notebook.
HIDDEN = 64
MAX_EPOCHS = 120
PATIENCE = 15
WEIGHT_DECAY = 0.0001
CRITERION = nn.CrossEntropyLoss()


def load_faces(path):
    mat = loadmat(path)
    groups = mat["facedat"].ravel()
    # The notebook iterates directories, then slices along each stack's third axis.
    stacks = [np.moveaxis(group, 2, 0) for group in groups]
    images = np.concatenate(stacks)
    labels = np.concatenate([
        np.repeat(str(name.item()), len(stack))
        for name, stack in zip(mat["dirnames"].ravel(), stacks)
    ])
    return images, labels


def group_split(labels):
    train, remaining = train_test_split(
        np.arange(len(labels)), test_size=0.30, stratify=labels, random_state=SEED
    )
    val, test = train_test_split(
        remaining, test_size=0.50, stratify=labels[remaining], random_state=SEED
    )
    return train, val, test


def input_features(scores, centers):
    if centers is None:
        return scores
    return np.column_stack((scores, centers.transform(scores)))


def network(n_features, n_classes, dropout):
    return nn.Sequential(
        nn.Linear(n_features, HIDDEN), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(HIDDEN, n_classes)
    )


def float_tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    scores = model(x)
    predictions = scores.argmax(dim=1)
    return CRITERION(scores, y).item(), predictions.numpy()


def metrics(truth, predictions, n_classes):
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, labels=np.arange(n_classes), average="macro", zero_division=0
    )
    return dict(
        images=len(truth), correct=int(np.sum(predictions == truth)),
        accuracy=float(accuracy_score(truth, predictions)), precision_macro=float(precision),
        recall_macro=float(recall), f1_macro=float(f1)
    )


def fit_trial(x_train, y_train, x_val, y_val, n_classes, lr, batch, dropout):
    torch.manual_seed(SEED)
    shuffler = torch.Generator().manual_seed(SEED)
    model = network(x_train.shape[1], n_classes, dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    history = []
    best_loss, best_epoch = float("inf"), 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for indices in torch.randperm(len(y_train), generator=shuffler).split(batch):
            optimizer.zero_grad()
            loss = CRITERION(model(x_train[indices]), y_train[indices])
            loss.backward()
            optimizer.step()

        # Both curves use weights from the end of the epoch with dropout disabled.
        train_loss, train_pred = evaluate(model, x_train, y_train)
        val_loss, val_pred = evaluate(model, x_val, y_val)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                            train_accuracy=float(np.mean(train_pred == y_train.numpy())),
                            val_accuracy=float(np.mean(val_pred == y_val.numpy()))))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            best_predictions = val_pred
        if epoch - best_epoch >= PATIENCE:
            break

    row = dict(learning_rate=lr, batch_size=batch, dropout=dropout, best_epoch=best_epoch,
               epochs_run=len(history), val_loss=best_loss,
               **metrics(y_val.numpy(), best_predictions, n_classes))
    return row, best_state, history


def train(pixels, labels, train_idx, val_idx):
    classes, encoded_train = np.unique(labels[train_idx], return_inverse=True)
    y_train = torch.from_numpy(encoded_train)
    y_val = torch.from_numpy(np.searchsorted(classes, labels[val_idx]))
    # Reproduce Tasks 1 and 2, including their 100-component fit before truncation.
    pixel_scaler = MinMaxScaler().fit(pixels[train_idx])
    train_scaled = pixel_scaler.transform(pixels[train_idx])
    pca = PCA(n_components=100, svd_solver="randomized", random_state=SEED).fit(train_scaled)
    train_scores = pca.transform(train_scaled)[:, :COMPONENTS]
    val_scores = pca.transform(pixel_scaler.transform(pixels[val_idx]))[:, :COMPONENTS]
    kmeans = KMeans(n_clusters=CENTERS, n_init=20, random_state=SEED).fit(train_scores)

    trials = []
    best_loss = float("inf")
    for name, centers in [("PCA", None), ("PCA + distances", kmeans)]:
        train_features = input_features(train_scores, centers)
        feature_scaler = StandardScaler().fit(train_features)
        x_train = float_tensor(feature_scaler.transform(train_features))
        x_val = float_tensor(feature_scaler.transform(input_features(val_scores, centers)))
        for lr, batch, dropout in product((0.001, 0.003), (16, 32), (0.0, 0.20)):
            row, state, history = fit_trial(
                x_train, y_train, x_val, y_val, len(classes), lr, batch, dropout
            )
            row["features"] = name
            trials.append(row)
            if row["val_loss"] < best_loss:
                best_loss = row["val_loss"]
                best_history, best_trial = history, row
                bundle = dict(classes=classes, pixel_scaler=pixel_scaler, pca=pca, centers=centers,
                              feature_scaler=feature_scaler, state=state, dropout=dropout)
    details = dict(trials=trials, best_trial=best_trial, history=best_history,
                   pca_variance=float(pca.explained_variance_ratio_[:COMPONENTS].sum()))
    return bundle, details


def predict(bundle, pixels):
    scaled = bundle["pixel_scaler"].transform(pixels)
    scores = bundle["pca"].transform(scaled)[:, :COMPONENTS]
    features = input_features(scores, bundle["centers"])
    x = float_tensor(bundle["feature_scaler"].transform(features))
    model = network(x.shape[1], len(bundle["classes"]), bundle["dropout"])
    model.load_state_dict(bundle["state"])
    model.eval()
    with torch.no_grad():
        return model(x)


def plot_architecture(bundle, path):
    scaler = bundle["feature_scaler"]
    feature_text = f"{COMPONENTS} PCA scores"
    if bundle["centers"] is not None:
        feature_text += f"\n+ {bundle['centers'].n_clusters} distances"
    stages = [
        (f"{scaler.n_features_in_} inputs", feature_text),
        (f"{HIDDEN} hidden units", "Dense layer\nReLU activation"),
        (f"{bundle['dropout']:.0%} dropout", "Random masking\nduring training"),
        (f"{len(bundle['classes'])} outputs", "Dense layer\none logit per ID")
    ]
    fig, ax = plt.subplots(figsize=(8, 1.35))
    ax.set(xlim=(0, 4), ylim=(0, 1))
    ax.set_axis_off()
    for i, (title, detail) in enumerate(stages):
        ax.add_patch(plt.Rectangle((i + 0.02, 0.11), 0.83, 0.77,
                                   facecolor="#f1f5f6", edgecolor="#96a9b2"))
        ax.text(i + 0.435, 0.69, title, ha="center", va="center",
                fontsize=11, fontweight="bold", color="#183748")
        ax.text(i + 0.435, 0.36, detail, ha="center", va="center", fontsize=10)
        if i < len(stages) - 1:
            ax.annotate("", (i + 1.02, 0.5), (i + 0.85, 0.5),
                        arrowprops=dict(arrowstyle="->", color="#42545b"))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(path, dpi=210, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_curves(history, best_epoch, path):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.15), layout="constrained")
    epochs = [r["epoch"] for r in history]
    for ax, metric, label in zip(axes, ("loss", "accuracy"), ("Cross-entropy loss", "Accuracy (%)")):
        factor = 100 if metric == "accuracy" else 1
        for split, name, color, style in [
            ("train", "Training", "#195779", "-"), ("val", "Validation", "#A04A24", "--")
        ]:
            ax.plot(epochs, [factor * r[f"{split}_{metric}"] for r in history],
                    linestyle=style, color=color, label=name, linewidth=1.8)
        ax.axvline(best_epoch, color="#555555", linewidth=1.1, linestyle=":",
                   label=f"Selected epoch {best_epoch}")
        ax.set(xlabel="Epoch", ylabel=label)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Cross-entropy loss (log scale)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_ylim(top=101.5)
    fig.savefig(path, dpi=210)
    plt.close(fig)


def plot_examples(images, true_labels, predicted, path):
    wrong = np.flatnonzero(true_labels != predicted)
    correct = np.flatnonzero(true_labels == predicted)
    # Show errors first, then correct examples from distinct subjects, in test order.
    positions = wrong[:3].tolist()
    displayed = set(true_labels[positions])
    for index in correct:
        if true_labels[index] not in displayed and len(positions) < 6:
            positions.append(int(index))
            displayed.add(true_labels[index])
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.4), layout="constrained")
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, i in zip(axes.flat, positions):
        ax.imshow(images[i], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"True {true_labels[i]}   /   Predicted {predicted[i]}",
                     fontsize=10, color="#853b23" if predicted[i] != true_labels[i] else "#183748")
    fig.savefig(path, dpi=205)
    plt.close(fig)
    return positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "umist_cropped.mat")
    parser.add_argument("--output", type=Path, default=ROOT / "task5_results")
    parser.add_argument("--evaluate-saved", action="store_true",
                        help="evaluate the local checkpoint without training or changing outputs")
    args = parser.parse_args()
    images, labels = load_faces(args.data)
    pixels = images.reshape(len(images), -1)
    train_idx, val_idx, test_idx = group_split(labels)
    checkpoint = args.output / "classifier.joblib"
    fingerprint = hashlib.sha256(args.data.read_bytes()).hexdigest()
    if args.evaluate_saved:
        bundle = joblib.load(checkpoint)
        if bundle["dataset_sha256"] != fingerprint:
            parser.error("Saved evaluation requires the same MAT file used for training.")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        bundle, details = train(pixels, labels, train_idx, val_idx)
        bundle["dataset_sha256"] = fingerprint
        joblib.dump(bundle, checkpoint, compress=3)
        selected = details["best_trial"]
        print(f"Selected {selected['features']}, epoch {selected['best_epoch']}")

    # Only the selected network reaches the test set.
    classes = bundle["classes"]
    scores_by_split = {}
    predicted_ids = {}
    for name, idx in [("validation", val_idx), ("test", test_idx)]:
        logits = predict(bundle, pixels[idx])
        truth = np.searchsorted(classes, labels[idx])
        pred = logits.argmax(1).numpy()
        predicted_ids[name] = classes[pred]
        scores_by_split[name] = metrics(truth, pred, len(classes))
        scores_by_split[name]["loss"] = CRITERION(logits, torch.from_numpy(truth)).item()
        print(name, json.dumps(scores_by_split[name]))
    if args.evaluate_saved:
        return

    test_labels = predicted_ids["test"]
    plot_architecture(bundle, args.output / "network_architecture.png")
    positions = plot_examples(images[test_idx], labels[test_idx], test_labels,
                              args.output / "sample_predictions.png")
    plot_curves(details["history"], selected["best_epoch"], args.output / "training_curves.png")
    # Adjacent frames must belong to the same original subject stack.
    train_rows = set(train_idx)
    adjacent_to_train = sum(
        any(j in train_rows and labels[j] == labels[i] for j in (i - 1, i + 1))
        for i in test_idx
    )
    details.update(
        seed=SEED, dataset_sha256=fingerprint, metrics=scores_by_split,
        test_images_with_adjacent_training_frame=adjacent_to_train,
        split_indices=dict(train=train_idx.tolist(), validation=val_idx.tolist(), test=test_idx.tolist()),
        sample_test_positions=positions,
        test_predictions=[dict(row=int(i), truth=str(labels[i]), prediction=str(label))
                          for i, label in zip(test_idx, test_labels)]
    )
    (args.output / "results.json").write_text(json.dumps(details, indent=2), encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        main()
