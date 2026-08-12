# run_all_methods.py
"""Train and evaluate ALL 9 methods on the same train/test split.
Outputs Train and Test metrics (ACC, PRE, REC, F1) for the unified bar chart.

Methods: CNN, DNN, DenseNet121, Bayes, SVM, RF, KNN, DeepSynergy, DeepSMCA(ResNetDNN)
"""

import os, sys, warnings, json
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from data_loader import load_all_data
from model_def import DeepSMCAModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


def compute_metrics(y_true, y_pred):
    return {
        "ACC": accuracy_score(y_true, y_pred),
        "PRE": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "REC": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def flatten_features(d1_dict, d2_dict, d3_dict, names):
    X = []
    for n in names:
        d1 = d1_dict[n]
        d2 = d2_dict[n]
        d3 = d3_dict[n].mean(axis=-1)  # (2639,32) -> (2639,)
        X.append(np.concatenate([d1, d2, d3]))
    return np.nan_to_num(np.array(X, dtype=np.float32))


# ── DNN model ────────────────────────────────────────────────────────
class SimpleDNN(nn.Module):
    def __init__(self, input_dim, hidden_dims=(512, 256, 128), num_classes=2, dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ── CNN model ────────────────────────────────────────────────────────
class SimpleCNN(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        # Reshape flat input to 1D signal, apply 1D convolutions
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3), nn.ReLU(), nn.BatchNorm1d(32),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.ReLU(), nn.BatchNorm1d(64),
            nn.MaxPool1d(4),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm1d(128),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
                                nn.Linear(64, num_classes))

    def forward(self, x):
        x = x.unsqueeze(1)  # (B, 1, D)
        x = self.conv(x).squeeze(-1)
        return self.fc(x)


# ── DenseNet121 (adapted for 1D) ────────────────────────────────────
class DenseNet121Classifier(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        from torchvision.models import densenet121
        self.projector = nn.Linear(input_dim, 224 * 224)
        self.densenet = densenet121(num_classes=num_classes)
        # Change first conv to accept 1 channel
        self.densenet.features.conv0 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    def forward(self, x):
        x = self.projector(x)
        x = x.view(-1, 1, 224, 224)
        return self.densenet(x)


def train_torch_model(model, X_train, y_train, X_valid, y_valid, epochs=80, lr=1e-4):
    """Train a PyTorch model and return train/test predictions."""
    model = model.to(DEVICE)
    n_pos = int(sum(y_train == 1))
    n_neg = int(sum(y_train == 0))
    w_neg = len(y_train) / (2.0 * max(n_neg, 1))
    w_pos = len(y_train) / (2.0 * max(n_pos, 1))
    weight = torch.tensor([w_neg, w_pos], dtype=torch.float32).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long))
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
    valid_ds = TensorDataset(torch.tensor(X_valid), torch.tensor(y_valid, dtype=torch.long))
    valid_dl = DataLoader(valid_ds, batch_size=64, shuffle=False)

    best_acc = 0
    best_state = None
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss_fn(model(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in valid_dl:
                xb = xb.to(DEVICE)
                preds = model(xb).argmax(dim=1).cpu()
                correct += (preds == yb).sum().item()
                total += len(yb)
        acc = correct / total
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    def predict(dl):
        all_preds = []
        with torch.no_grad():
            for xb, yb in dl:
                xb = xb.to(DEVICE)
                all_preds.extend(model(xb).argmax(dim=1).cpu().numpy())
        return np.array(all_preds)

    return predict(train_dl), predict(valid_dl)


def main():
    # Load data
    (train_names, valid_names, d1_dict, d2_dict, d3_dict,
     labels_dict, d1_scaler, d2_scaler, d1_names, d2_cols) = load_all_data(str(DEVICE))

    y_train = np.array([labels_dict[n] for n in train_names])
    y_valid = np.array([labels_dict[n] for n in valid_names])
    print(f"\nTrain: {len(train_names)} ({sum(y_train==1)} pos / {sum(y_train==0)} neg)")
    print(f"Valid: {len(valid_names)} ({sum(y_valid==1)} pos / {sum(y_valid==0)} neg)")

    X_train = flatten_features(d1_dict, d2_dict, d3_dict, train_names)
    X_valid = flatten_features(d1_dict, d2_dict, d3_dict, valid_names)
    input_dim = X_train.shape[1]
    print(f"Feature dim: {input_dim}")

    results = {}

    # ── 1. DeepSMCA (ResNetDNN) ──────────────────────────────────────
    print("\n[1/9] DeepSMCA (ResNetDNN)...")
    from data_loader import DeepSMCADataset
    model = DeepSMCAModel().to(DEVICE)
    state_dict = torch.load(config.RESNET_WEIGHTS, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    # Train predictions
    train_ds = DeepSMCADataset(train_names, d1_dict, d2_dict, d3_dict, labels_dict)
    train_dl = DataLoader(train_ds, batch_size=64, shuffle=False)
    valid_ds = DeepSMCADataset(valid_names, d1_dict, d2_dict, d3_dict, labels_dict)
    valid_dl = DataLoader(valid_ds, batch_size=64, shuffle=False)

    def predict_deepsmca(dl):
        preds = []
        with torch.no_grad():
            for d1, d2, d3, label in dl:
                d1, d2, d3 = d1.to(DEVICE), d2.to(DEVICE), d3.to(DEVICE)
                output = model(d1, d2, d3)
                preds.extend(output.argmax(dim=1).cpu().numpy())
        return np.array(preds)

    train_pred = predict_deepsmca(train_dl)
    valid_pred = predict_deepsmca(valid_dl)
    y_train_ds = np.array([labels_dict[n] for n in train_ds.names])
    y_valid_ds = np.array([labels_dict[n] for n in valid_ds.names])
    results["ResNetDNN"] = {"Train": compute_metrics(y_train_ds, train_pred),
                            "Test": compute_metrics(y_valid_ds, valid_pred)}
    print(f"  Train ACC={results['ResNetDNN']['Train']['ACC']:.4f}, "
          f"Test ACC={results['ResNetDNN']['Test']['ACC']:.4f}")

    # ── 2. SVM ───────────────────────────────────────────────────────
    print("\n[2/9] SVM...")
    svm = SVC(kernel="rbf", class_weight="balanced", random_state=config.RANDOM_SEED)
    svm.fit(X_train, y_train)
    results["SVM"] = {"Train": compute_metrics(y_train, svm.predict(X_train)),
                      "Test": compute_metrics(y_valid, svm.predict(X_valid))}
    print(f"  Train ACC={results['SVM']['Train']['ACC']:.4f}, "
          f"Test ACC={results['SVM']['Test']['ACC']:.4f}")

    # ── 3. Bayes ─────────────────────────────────────────────────────
    print("\n[3/9] Bayes...")
    bayes = GaussianNB()
    bayes.fit(X_train, y_train)
    results["Bayes"] = {"Train": compute_metrics(y_train, bayes.predict(X_train)),
                        "Test": compute_metrics(y_valid, bayes.predict(X_valid))}
    print(f"  Train ACC={results['Bayes']['Train']['ACC']:.4f}, "
          f"Test ACC={results['Bayes']['Test']['ACC']:.4f}")

    # ── 4. RF ────────────────────────────────────────────────────────
    print("\n[4/9] Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=config.RANDOM_SEED)
    rf.fit(X_train, y_train)
    results["RF"] = {"Train": compute_metrics(y_train, rf.predict(X_train)),
                     "Test": compute_metrics(y_valid, rf.predict(X_valid))}
    print(f"  Train ACC={results['RF']['Train']['ACC']:.4f}, "
          f"Test ACC={results['RF']['Test']['ACC']:.4f}")

    # ── 5. KNN ───────────────────────────────────────────────────────
    print("\n[5/9] KNN...")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    results["KNN"] = {"Train": compute_metrics(y_train, knn.predict(X_train)),
                      "Test": compute_metrics(y_valid, knn.predict(X_valid))}
    print(f"  Train ACC={results['KNN']['Train']['ACC']:.4f}, "
          f"Test ACC={results['KNN']['Test']['ACC']:.4f}")

    # ── 6. DNN ───────────────────────────────────────────────────────
    print("\n[6/9] DNN...")
    dnn = SimpleDNN(input_dim)
    dnn_train_pred, dnn_valid_pred = train_torch_model(dnn, X_train, y_train, X_valid, y_valid, epochs=80)
    results["DNN"] = {"Train": compute_metrics(y_train, dnn_train_pred),
                      "Test": compute_metrics(y_valid, dnn_valid_pred)}
    print(f"  Train ACC={results['DNN']['Train']['ACC']:.4f}, "
          f"Test ACC={results['DNN']['Test']['ACC']:.4f}")

    # ── 7. CNN ───────────────────────────────────────────────────────
    print("\n[7/9] CNN...")
    cnn = SimpleCNN(input_dim)
    cnn_train_pred, cnn_valid_pred = train_torch_model(cnn, X_train, y_train, X_valid, y_valid, epochs=80)
    results["CNN"] = {"Train": compute_metrics(y_train, cnn_train_pred),
                      "Test": compute_metrics(y_valid, cnn_valid_pred)}
    print(f"  Train ACC={results['CNN']['Train']['ACC']:.4f}, "
          f"Test ACC={results['CNN']['Test']['ACC']:.4f}")

    # ── 8. DenseNet121 ───────────────────────────────────────────────
    print("\n[8/9] DenseNet121...")
    dense = DenseNet121Classifier(input_dim)
    dense_train_pred, dense_valid_pred = train_torch_model(
        dense, X_train, y_train, X_valid, y_valid, epochs=50, lr=5e-5)
    results["DenseNet121"] = {"Train": compute_metrics(y_train, dense_train_pred),
                              "Test": compute_metrics(y_valid, dense_valid_pred)}
    print(f"  Train ACC={results['DenseNet121']['Train']['ACC']:.4f}, "
          f"Test ACC={results['DenseNet121']['Test']['ACC']:.4f}")

    # ── 9. DeepSynergy ───────────────────────────────────────────────
    print("\n[9/9] DeepSynergy...")
    from model_def import DeepSynergyModel
    ds = DeepSynergyModel(input_dim)
    ds_train_pred, ds_valid_pred = train_torch_model(ds, X_train, y_train, X_valid, y_valid, epochs=80)
    results["DeepSynergy"] = {"Train": compute_metrics(y_train, ds_train_pred),
                              "Test": compute_metrics(y_valid, ds_valid_pred)}
    print(f"  Train ACC={results['DeepSynergy']['Train']['ACC']:.4f}, "
          f"Test ACC={results['DeepSynergy']['Test']['ACC']:.4f}")

    # ── Save results ─────────────────────────────────────────────────
    with open(os.path.join(config.TABLES_DIR, "all_methods_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Print summary table
    print(f"\n{'='*80}")
    print(f"{'Method':<15} {'Train ACC':>10} {'Train PRE':>10} {'Train REC':>10} {'Train F1':>10} "
          f"{'Test ACC':>10} {'Test PRE':>10} {'Test REC':>10} {'Test F1':>10}")
    print(f"{'='*80}")
    order = ["CNN", "DNN", "DenseNet121", "Bayes", "SVM", "RF", "KNN", "DeepSynergy", "ResNetDNN"]
    for m in order:
        if m not in results:
            continue
        tr = results[m]["Train"]
        te = results[m]["Test"]
        print(f"{m:<15} {tr['ACC']:>10.4f} {tr['PRE']:>10.4f} {tr['REC']:>10.4f} {tr['F1']:>10.4f} "
              f"{te['ACC']:>10.4f} {te['PRE']:>10.4f} {te['REC']:>10.4f} {te['F1']:>10.4f}")

    # ── Generate unified bar chart ───────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.size": 13,
        "axes.labelsize": 14, "xtick.labelsize": 11, "ytick.labelsize": 12,
        "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    })

    colors = {"ACC": "#A8C8E8", "PRE": "#F5C5A3", "REC": "#C8C8C8", "F1": "#B8D8A8"}
    metrics = ["ACC", "PRE", "REC", "F1"]

    fig, ax = plt.subplots(figsize=(16, 5.5))
    bar_w = 0.17
    sub_gap = 0.08  # gap between Train and Test within a method

    for i, method in enumerate(order):
        if method not in results:
            continue
        x_base = i * (2 * len(metrics) * bar_w + sub_gap + 0.5)
        # Train bars
        for j, metric in enumerate(metrics):
            val = results[method]["Train"][metric]
            x = x_base + j * bar_w
            ax.bar(x, val, bar_w * 0.9, color=colors[metric], edgecolor="#888", linewidth=0.4, alpha=0.85)
        # Test bars
        for j, metric in enumerate(metrics):
            val = results[method]["Test"][metric]
            x = x_base + len(metrics) * bar_w + sub_gap + j * bar_w
            ax.bar(x, val, bar_w * 0.9, color=colors[metric], edgecolor="#888", linewidth=0.4, alpha=0.85)

    # X-axis labels
    tick_positions = []
    tick_labels_list = []
    method_centers = []
    for i, method in enumerate(order):
        if method not in results:
            continue
        x_base = i * (2 * len(metrics) * bar_w + sub_gap + 0.5)
        train_center = x_base + (len(metrics) - 1) * bar_w / 2
        test_center = x_base + len(metrics) * bar_w + sub_gap + (len(metrics) - 1) * bar_w / 2
        tick_positions.extend([train_center, test_center])
        tick_labels_list.extend(["Train", "Test"])
        method_centers.append((train_center + test_center) / 2)

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels_list, fontsize=10)

    # Method names below
    for center, method in zip(method_centers, order):
        if method not in results:
            continue
        ax.text(center, 0.47, method, ha="center", va="top", fontsize=11, fontweight="bold")

    # Vertical separators
    for i in range(1, len(order)):
        x_sep = (method_centers[i-1] + method_centers[i]) / 2
        ax.axvline(x_sep, color="#CCCCCC", linewidth=0.8, ymin=0, ymax=1)

    ax.set_ylim(0.5, 1.0)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
    ax.yaxis.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[m], edgecolor="#888", label=m) for m in metrics]
    ax.legend(handles=legend_elements, loc="upper center", ncol=4, frameon=True,
              framealpha=0.9, edgecolor="#CCC", fontsize=11, bbox_to_anchor=(0.5, 1.05))

    plt.tight_layout()
    fig_path = os.path.join(config.FIGURES_DIR, "model_comparison_unified.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"\nSaved: {fig_path}")


if __name__ == "__main__":
    main()
