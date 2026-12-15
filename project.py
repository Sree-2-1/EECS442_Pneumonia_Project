from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

CLASSES = {"NORMAL": 0, "PNEUMONIA": 1}
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_data_root(spec: str | None) -> Path:
    candidates = []
    if spec:
        candidates.append(Path(spec).expanduser())
    else:
        p = Path("data_location.txt")
        if p.exists():
            candidates.append(Path(p.read_text(encoding="utf-8").strip()))
        candidates.append(Path("data"))

    for candidate in candidates:
        if not candidate.is_dir():
            continue
        possible = [candidate]
        possible.extend(x for x in candidate.rglob("train") if x.is_dir())
        for train in possible:
            root = train.parent if train.name.lower() == "train" else train
            if (root / "train").is_dir() and (root / "test").is_dir():
                if all((root / "train" / label).is_dir() for label in CLASSES):
                    return root.resolve()
    raise FileNotFoundError(
        "Cannot locate dataset. Run 'python download_data.py' or pass "
        "--data-root PATH containing train/NORMAL, train/PNEUMONIA, "
        "test/NORMAL, test/PNEUMONIA."
    )


def gather(root: Path, split: str) -> list[tuple[str, int]]:
    rows = []
    for class_name, target in CLASSES.items():
        directory = root / split / class_name
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing: {directory}")
        rows.extend((str(p), target) for p in sorted(directory.rglob("*"))
                    if p.is_file() and p.suffix.lower() in EXTS)
    if not rows:
        raise ValueError(f"No images in {root / split}")
    return rows


def patient_group(filename: str, label: int) -> str:
    name = Path(filename).stem.upper()
    if label == 1:
        match = re.search(r"PERSON(\d+)_(BACTERIA|VIRUS)", name)
        if match:
            return f"1:PERSON-{match.group(1)}:{match.group(2)}"
    elif label == 0:
        match = re.search(r"(NORMAL\d+)-IM-(\d+)", name)
        if match:
            return f"0:{match.group(1)}:IM-{match.group(2)}"
        match = re.search(r"IM-(\d+)", name)
        if match:
            return f"0:IM-{match.group(1)}"
    return f"{label}:FILENAME:{name}"


def make_splits(root: Path, seed: int, val_fraction: float):
    raw_train = gather(root, "train")
    raw_test = gather(root, "test")
    tr, val = [], []
    for label in (0, 1):
        subset = [row for row in raw_train if row[1] == label]
        groups = [patient_group(path, label) for path, _ in subset]
        if len(set(groups)) < 2:
            raise ValueError("Need at least two filename-derived groups per class")
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction,
                                     random_state=seed)
        a, b = next(splitter.split(subset, groups=groups))
        tr.extend(subset[i] for i in a)
        val.extend(subset[i] for i in b)
    random.Random(seed).shuffle(tr)
    random.Random(seed + 1).shuffle(val)
    train_ids = {patient_group(*row) for row in tr}
    val_ids = {patient_group(*row) for row in val}
    assert train_ids.isdisjoint(val_ids), "Filename group leakage into validation"
    return tr, val, raw_test


def maybe_limit(rows, n: int, seed=42):
    if not n or len(rows) <= n:
        return rows

    rng = random.Random(seed)
    a = [r for r in rows if r[1] == 0]
    b = [r for r in rows if r[1] == 1]
    rng.shuffle(a)
    rng.shuffle(b)
    k = max(1, round(n * len(a) / len(rows)))
    chosen = a[:k] + b[:max(1, n-k)]
    rng.shuffle(chosen)
    return chosen[:n]


class XrayDataset(Dataset):
    def __init__(self, rows, image_size=224, augment=False, corruption="clean"):
        self.rows = rows
        self.corruption = corruption
        ops = [transforms.Resize((image_size, image_size))]
        if augment:

            ops += [
                transforms.RandomRotation(8, fill=0),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
            ]
        self.to_tensor = transforms.Compose(ops + [transforms.ToTensor()])
        self.normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, label = self.rows[idx]
        with Image.open(path) as src:
            img = src.convert("RGB")
        if self.corruption == "dark":
            img = ImageEnhance.Brightness(img).enhance(0.60)
        elif self.corruption == "blur":
            img = img.filter(ImageFilter.GaussianBlur(radius=1.6))
        tensor = self.to_tensor(img)
        if self.corruption == "noise":

            g = torch.Generator().manual_seed(13991 + idx)
            tensor = (tensor + 0.08 * torch.randn(tensor.shape, generator=g)).clamp(0, 1)
        return self.normalize(tensor), torch.tensor(label, dtype=torch.float32)


def build_model(arch: str, weights: str):
    if arch == "resnet18":
        w = models.ResNet18_Weights.DEFAULT if weights == "imagenet" else None
        model = models.resnet18(weights=w)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif arch == "densenet121":
        w = models.DenseNet121_Weights.DEFAULT if weights == "imagenet" else None
        model = models.densenet121(weights=w)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return model


def metric_dict(y, prob, threshold=0.5):
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    ans = dict(n=int(len(y)), threshold=float(threshold),
               accuracy=float(accuracy_score(y, pred)),
               precision=float(precision_score(y, pred, zero_division=0)),
               recall=float(recall_score(y, pred, zero_division=0)),
               f1=float(f1_score(y, pred, zero_division=0)),
               confusion_matrix=cm.tolist(),
               false_negatives=int(cm[1, 0]), false_positives=int(cm[0, 1]))
    if len(set(y)) == 2:
        ans["auroc"] = float(roc_auc_score(y, prob))
        ans["auprc"] = float(average_precision_score(y, prob))
    else:
        ans["auroc"] = None
        ans["auprc"] = None
    return ans


def evaluate_loader(model, loader, device, loss_fn=None):
    model.eval()
    all_y, all_prob = [], []
    loss_total, n = 0.0, 0
    with torch.no_grad():
        for images, target in loader:
            images = images.to(device)
            target = target.to(device)
            logits = model(images).flatten()
            if loss_fn is not None:
                loss_total += float(loss_fn(logits, target).item()) * len(target)
            all_prob.extend(torch.sigmoid(logits).cpu().tolist())
            all_y.extend(target.int().cpu().tolist())
            n += len(target)
    met = metric_dict(all_y, all_prob)
    met["loss"] = (loss_total / n if loss_fn is not None else None)
    return met, all_y, all_prob


def make_loader(rows, size, batch, augment, workers, shuffle=False, corruption="clean"):
    return DataLoader(XrayDataset(rows, size, augment, corruption), batch_size=batch,
                      shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available())


def save_json(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_checkpoint(path, device):

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["config"]["arch"], weights="none")
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt["config"]


def train(args):
    seed_everything(args.seed)
    root = resolve_data_root(args.data_root)
    train_rows, val_rows, _ = make_splits(root, args.seed, args.val_fraction)
    train_rows = maybe_limit(train_rows, args.limit_train, args.seed)
    val_rows = maybe_limit(val_rows, args.limit_val, args.seed)
    if len(set(y for _, y in val_rows)) < 2:
        raise ValueError("Validation requires both classes; increase --limit-val")
    run_name = f"{args.arch}_{'aug' if args.augment else 'plain'}"
    out = Path(args.out) / run_name
    out.mkdir(parents=True, exist_ok=True)
    weights_path = out / "best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] {run_name} device={device} samples={len(train_rows)} val={len(val_rows)}")
    train_loader = make_loader(train_rows, args.image_size, args.batch_size, args.augment,
                               args.workers, shuffle=True)
    val_loader = make_loader(val_rows, args.image_size, args.batch_size, False,
                             args.workers)
    model = build_model(args.arch, args.weights).to(device)
    counts = Counter(y for _, y in train_rows)
    pos_weight = torch.tensor([counts[0] / max(counts[1], 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    best_auc = -float("inf")
    best_epoch = 0
    config = dict(arch=args.arch, augment=args.augment, seed=args.seed, weights=args.weights,
                  image_size=args.image_size, batch_size=args.batch_size,
                  learning_rate=args.lr, epochs=args.epochs,
                  val_fraction=args.val_fraction, data_root=str(root),
                  train_n=len(train_rows), val_n=len(val_rows),
                  train_counts={str(k): v for k,v in counts.items()},
                  limit_train=args.limit_train, limit_val=args.limit_val)
    save_json(config, out / "config.json")

    save_json({"train": [str(Path(path).relative_to(root)) for path, _ in train_rows],
               "val": [str(Path(path).relative_to(root)) for path, _ in val_rows],
               "official_test": [str(Path(path).relative_to(root)) for path, _ in gather(root, "test")]},
              out / "split_manifest.json")
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, target in train_loader:
            images, target = images.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=amp):
                logits = model(images).flatten()
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(target)
            seen += len(target)
        v, _, _ = evaluate_loader(model, val_loader, device, criterion)
        entry = dict(epoch=epoch, train_loss=running_loss/max(seen, 1),
                     val_loss=v["loss"], val_accuracy=v["accuracy"],
                     val_f1=v["f1"], val_auroc=v["auroc"])
        history.append(entry)

        score = v["auroc"] if v["auroc"] is not None else -v["loss"]
        if score > best_auc:
            best_auc, best_epoch = score, epoch
            torch.save({"state_dict": model.state_dict(), "config": config}, weights_path)
        print(f"  Epoch {epoch:02d}/{args.epochs}: train loss={entry['train_loss']:.4f} "
              f"val loss={v['loss']:.4f} val AUROC={v['auroc']:.4f} val F1={v['f1']:.4f}")
        save_json(history, out / "history.json")
    save_json(dict(best_epoch=best_epoch, best_val_auroc=best_auc,
                   elapsed_seconds=time.time()-start), out / "training_summary.json")
    print(f"  Saved best checkpoint (epoch {best_epoch}): {weights_path}")


def evaluate(args):
    root = resolve_data_root(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = Path(args.out) / args.run / "best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"No trained model: {checkpoint}")
    model, conf = load_checkpoint(checkpoint, device)
    rows = gather(root, "test")
    rows = maybe_limit(rows, args.limit_test, conf["seed"])
    if len(set(y for _, y in rows)) < 2:
        raise ValueError("Test requires both classes; increase --limit-test")
    out = checkpoint.parent
    output = dict(run=args.run, checkpoint_epoch=json.loads((out / "training_summary.json").read_text())["best_epoch"],
                  test_n=len(rows), results={})
    for condition in ("clean", "dark", "blur", "noise"):
        loader = make_loader(rows, conf["image_size"], args.batch_size, False,
                             args.workers, corruption=condition)
        metrics, y, p = evaluate_loader(model, loader, device)
        output["results"][condition] = metrics
        if condition == "clean":
            with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["path", "label", "prob_pneumonia", "pred_label_at_0.5"])
                for (path, label), prob in zip(rows, p):
                    writer.writerow([path, label, f"{prob:.8f}", int(prob >= 0.5)])
            fpr, tpr, _ = roc_curve(y, p)
            output["roc"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        print(f"[TEST] {args.run:22} {condition:5} "
              f"n={len(rows):4} AUROC={metrics['auroc']:.4f} "
              f"F1={metrics['f1']:.4f} recall={metrics['recall']:.4f}")
    save_json(output, out / "metrics.json")


def add_labels(ax, bars):
    for bar in bars:
        ax.annotate(f"{bar.get_height():.3f}",
                    (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)


def compare(args):
    names = ["resnet18_plain", "resnet18_aug", "densenet121_plain", "densenet121_aug"]
    base = Path(args.out)
    rows = []
    for name in names:
        p = base / name / "metrics.json"
        if not p.exists():
            print(f"[SKIP] No test metrics yet for {name}")
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        clean = data["results"]["clean"]
        rows.append(dict(run=name, accuracy=clean["accuracy"], precision=clean["precision"],
                         recall=clean["recall"], f1=clean["f1"], auroc=clean["auroc"],
                         false_negatives=clean["false_negatives"],
                         n=clean["n"]))
    if not rows:
        raise FileNotFoundError("No metrics.json found; run evaluate first")
    figs = Path(args.figures)
    figs.mkdir(parents=True, exist_ok=True)
    with (base / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = [r["run"].replace("_", "\n") for r in rows]
    xs = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.18
    for i, metric in enumerate(("accuracy", "recall", "f1", "auroc")):
        bars = ax.bar(xs+(i-1.5)*width, [r[metric] for r in rows], width, label=metric.upper())
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score on official test set")
    ax.set_title("Architecture × augmentation ablation")
    ax.legend(ncol=4, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figs / "comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in [r["run"] for r in rows]:
        data = json.loads((base / name / "metrics.json").read_text())
        conditions = ["clean", "dark", "blur", "noise"]
        for ax, metric in zip(axes, ("auroc", "recall")):
            ax.plot(conditions, [data["results"][c][metric] for c in conditions],
                    marker="o", label=name)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel(metric.upper())
            ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.suptitle("Robustness under synthetic image degradation")
    fig.tight_layout()
    fig.savefig(figs / "robustness.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in [r["run"] for r in rows]:
        hpath = base / name / "history.json"
        if not hpath.exists():
            continue
        h = json.loads(hpath.read_text())
        axes[0].plot([z["epoch"] for z in h], [z["train_loss"] for z in h], label=name)
        axes[1].plot([z["epoch"] for z in h], [z["val_auroc"] for z in h], label=name)
    axes[0].set_title("Training loss"); axes[0].set_xlabel("Epoch")
    axes[1].set_title("Validation AUROC"); axes[1].set_xlabel("Epoch")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "learning_curves.png", dpi=180)
    plt.close(fig)

    fig, axs = plt.subplots(1, len(rows), figsize=(3.7*len(rows), 3.7), squeeze=False)
    for ax, r in zip(axs[0], rows):
        dat = json.loads((base / r["run"] / "metrics.json").read_text())
        cm = np.array(dat["results"]["clean"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=13)
        ax.set_xticks([0, 1], ["Normal", "Pneumonia"], rotation=30)
        ax.set_yticks([0, 1], ["Normal", "Pneumonia"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(r["run"].replace("_", " "), fontsize=10)
    fig.tight_layout()
    fig.savefig(figs / "confusion_matrices.png", dpi=180)
    plt.close(fig)
    print("[DONE] summary.csv, comparison.png, robustness.png, learning_curves.png, confusion_matrices.png")


def architecture_figure(args):
    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 2.6); ax.axis("off")
    captions = ["Pediatric X-ray\nRGB, 224×224", "Preprocess\n+ optional augmentation",
                "ResNet-18 / DenseNet-121\nImageNet initialization",
                "Single logit\nSigmoid", "Normal / Pneumonia\nProbabilistic prediction"]
    centers = [1.05, 3.2, 5.6, 8.0, 10.0]
    widths = [1.85, 2.05, 2.45, 1.6, 1.8]
    for cx, width, title in zip(centers, widths, captions):
        rect = plt.Rectangle((cx-width/2, .72), width, 1.14,
                             ec="#294263", fc="#eaf0f6", lw=1.4)
        ax.add_patch(rect)
        ax.text(cx, 1.29, title, ha="center", va="center", fontsize=8.5)
    for i in range(len(centers)-1):
        ax.annotate("", xy=(centers[i+1]-widths[i+1]/2-.07, 1.29),
                    xytext=(centers[i]+widths[i]/2+.07,1.29),
                    arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(5.5, 2.3, "EECS 442 classification pipeline", fontsize=13,
            weight="bold", ha="center")
    Path(args.figures).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(args.figures) / "architecture.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] {args.figures}/architecture.png")

    fig, ax = plt.subplots(figsize=(11, 4.1))
    ax.set_xlim(0, 11); ax.set_ylim(-0.2, 4.1); ax.axis("off")
    def node(cx, cy, label, w=1.55):
        ax.add_patch(plt.Rectangle((cx-w/2, cy-.37), w, .74,
                    edgecolor="#294263", facecolor="#eaf0f6", lw=1.4))
        ax.text(cx, cy, label, fontsize=9, ha="center", va="center")
    def arrow(x0,y0,x1,y1):
        ax.annotate("", xy=(x1,y1), xytext=(x0,y0),
                    arrowprops=dict(arrowstyle="->", lw=1.5, color="#294263"))
    ax.text(.1,3.55, "ResNet-18: residual addition", fontsize=12, weight="bold")
    for x, t in zip([1.0, 3.2, 5.4, 7.6, 9.7],
                    ["Input x", "Conv block F(x)", "Add: x + F(x)", "Residual blocks", "Binary head"]):
        node(x, 2.75, t, 1.75)
    for x0,x1 in [(1.92,2.28),(4.12,4.48),(6.32,6.68),(8.52,8.78)]:
        arrow(x0,2.75,x1,2.75)

    ax.plot([1.0,1.0,5.4,5.4],[3.13,3.33,3.33,3.13], color="#b15a41", lw=1.7)
    ax.text(3.2,3.4,"Identity skip connection", color="#b15a41", ha="center",fontsize=8)
    ax.text(.1,1.6, "DenseNet-121: feature concatenation", fontsize=12, weight="bold")
    for x,t in zip([1.0,3.2,5.4,7.6,9.7],
                   ["Input x", "Conv features f1", "Concat [x, f1]", "Conv features f2", "Binary head"]):
        node(x,.70,t,1.75)
    for x0,x1 in [(1.92,2.28),(4.12,4.48),(6.32,6.68),(8.52,8.78)]:
        arrow(x0,.70,x1,.70)
    ax.plot([1,1,5.4,5.4],[.33,.05,.05,.33], color="#b15a41", lw=1.7)
    ax.text(3.2,-.12,"Earlier feature maps reused",color="#b15a41",ha="center",fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(args.figures) / "architectures_compare.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] {args.figures}/architectures_compare.png")


def gradcam(args):
    root = resolve_data_root(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = Path(args.out) / args.run / "best.pt"
    model, config = load_checkpoint(checkpoint, device)
    model.eval()
    target_layer = (model.layer4[-1].conv2 if config["arch"] == "resnet18"
                    else model.features.denseblock4.denselayer16.conv2)
    storage = {}
    def capture(_, __, output):
        storage["features"] = output.detach()
        output.register_hook(lambda g: storage.__setitem__("gradient", g.detach()))
    handle = target_layer.register_forward_hook(capture)
    samples = gather(root, "test")
    rng = random.Random(config["seed"])
    normal = [r for r in samples if r[1] == 0]
    pneumonia = [r for r in samples if r[1] == 1]
    rng.shuffle(normal); rng.shuffle(pneumonia)
    half = max(1, args.samples//2)
    selected = (normal[:half] + pneumonia[:args.samples-half])[:args.samples]
    if not selected:
        raise ValueError("No images for CAM")
    transform = XrayDataset(selected, config["image_size"])
    fig, axes = plt.subplots(len(selected), 3, figsize=(10, 3.1 * len(selected)),
                             squeeze=False)
    for i, (path, label) in enumerate(selected):
        x, _ = transform[i]
        x = x.unsqueeze(0).to(device)
        model.zero_grad(set_to_none=True)
        storage.clear()
        logit = model(x)[0, 0]
        prob = float(torch.sigmoid(logit).item())
        (logit if prob >= 0.5 else -logit).backward()
        feature = storage["features"]
        grad = storage["gradient"]
        cam = (feature * grad.mean(dim=(2,3), keepdim=True)).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam, size=(config["image_size"],)*2,
                                               mode="bilinear", align_corners=False)[0,0]
        heat = cam.cpu().numpy()
        heat = (heat - heat.min()) / (np.ptp(heat) + 1e-8)
        img = x[0].detach().cpu()
        for c in range(3):
            img[c] = img[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
        gray = np.clip(img.mean(dim=0).numpy(),0,1)
        axes[i,0].imshow(gray, cmap="gray", vmin=0, vmax=1)
        axes[i,1].imshow(heat, cmap="jet", vmin=0, vmax=1)
        axes[i,2].imshow(gray, cmap="gray", vmin=0, vmax=1)
        axes[i,2].imshow(heat, cmap="jet", alpha=0.40, vmin=0, vmax=1)
        axes[i,0].set_ylabel(f"True: {'Pneumonia' if label else 'Normal'}\nP(pneu)={prob:.2f}",fontsize=9)
        for j, name in enumerate(("X-ray", "Grad-CAM", "Overlay")):
            axes[i,j].set_title(name,fontsize=10); axes[i,j].set_xticks([]); axes[i,j].set_yticks([])
    handle.remove()
    fig.suptitle(f"Grad-CAM (predicted-class score): {args.run} — qualitative only",fontsize=12)
    fig.tight_layout()
    Path(args.figures).mkdir(parents=True, exist_ok=True)
    path = Path(args.figures) / f"gradcam_{args.run}.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] {path}")


def check(args):
    root = resolve_data_root(args.data_root)
    tr, val, test = make_splits(root, args.seed, args.val_fraction)
    print(f"Dataset: {root}")
    for label, rows in (("train", tr),("validation", val),("test", test)):
        counts = Counter(y for _,y in rows)
        print(f"{label:11} n={len(rows):5} normal={counts[0]:5} pneumonia={counts[1]:5}")
    print("Original tiny val/ folder is ignored. Official test/ is reserved for final evaluation.")
    print("WARNING: filename-derived patient grouping is approximate, not verified patient IDs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "train", "evaluate", "compare", "gradcam", "architecture"])
    parser.add_argument("--data-root", default=None, help="Dataset folder (or run download_data.py)")
    parser.add_argument("--out", default="results")
    parser.add_argument("--figures", default="figures")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--arch", choices=["resnet18", "densenet121"], default="resnet18")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0,
                        help="0 works on Windows. Try 2-4 on Linux HPC.")
    parser.add_argument("--run", default="resnet18_plain")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--limit-train", type=int, default=0,
                        help="Debug only. 0=full dataset; do not use limited runs in final results.")
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--limit-test", type=int, default=0)
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "compare":
        compare(args)
    elif args.command == "gradcam":
        gradcam(args)
    elif args.command == "architecture":
        architecture_figure(args)
    else:
        check(args)

if __name__ == "__main__":
    main()
