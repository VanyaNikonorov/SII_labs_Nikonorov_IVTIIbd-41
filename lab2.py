import argparse
import copy
import csv
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms as T

from name import (MEAN, STD, build_model, predict_all, print_confusion,
                           print_examples, run_epoch, set_seed)


def make_train_transforms(size: int):
    norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
    resize = T.Resize((size, size))
    rrc = T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25))
    flip = T.RandomHorizontalFlip()
    geo = [T.RandomAffine(degrees=20, translate=(0.1, 0.1), scale=(0.9, 1.1))]
    color = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)
    erase = T.RandomErasing(p=0.25, scale=(0.02, 0.15), value="random")

    return {
        "baseline":  (T.Compose([resize] + norm), False),                     # без аугментации
        "flip":      (T.Compose([resize, flip] + norm), False),               # только отражение
        "geometric": (T.Compose([rrc, flip] + geo + norm), False),            # геометрия
        "color":     (T.Compose([resize, flip, color] + norm), False),        # цвет
        "full":      (T.Compose([rrc, flip] + geo + [color] + norm + [erase]), False),  # всё вместе
        "randaug":   (T.Compose([rrc, flip, T.RandAugment(num_ops=2, magnitude=9)]
                                + norm + [erase]), False),                    # автоматический подбор
        "full+mix":  (T.Compose([rrc, flip] + geo + [color] + norm + [erase]), True),  # + смешивание картинок
    }


def eval_transform(size: int):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def mix_batch(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha)
    perm = torch.randperm(x.size(0), device=x.device)
    if np.random.rand() < 0.5:
        x = lam * x + (1 - lam) * x[perm]
    else:
        _, _, h, w = x.shape
        cut = np.sqrt(1 - lam)
        ch, cw = int(h * cut), int(w * cut)
        cy, cx = np.random.randint(h), np.random.randint(w)
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
        lam = 1 - ((y2 - y1) * (x2 - x1) / (h * w))
    return x, y, y[perm], lam


def train_epoch_mix(model, loader, criterion, optimizer, device):
    model.train()
    tot_loss, correct, total = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x, ya, yb, lam = mix_batch(x, y)
        out = model(x)
        loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pred = out.argmax(1)
        correct += (lam * (pred == ya).sum() + (1 - lam) * (pred == yb).sum()).item()
        tot_loss += loss.item() * x.size(0)
        total += x.size(0)
    return tot_loss / total, correct / total

def split_indices(n, val_frac=0.15, test_frac=0.15, seed=42):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_val, n_test = int(n * val_frac), int(n * test_frac)
    return idx[n_val + n_test:], idx[:n_val], idx[n_val:n_val + n_test]


def run_experiment(name, train_tf, use_mix, args, root, idx, device, classes):
    set_seed(42)
    tr_idx, va_idx, te_idx = idx
    train_ds = Subset(datasets.ImageFolder(root, train_tf), tr_idx)
    eval_full = datasets.ImageFolder(root, eval_transform(args.img_size))
    val_ds, test_ds = Subset(eval_full, va_idx), Subset(eval_full, te_idx)

    mk = lambda ds, sh: DataLoader(ds, args.batch_size, shuffle=sh, num_workers=args.workers)
    train_dl, val_dl, test_dl = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False)

    model = build_model(args.model, len(classes), args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    best_acc, best_state, last_train_acc = 0.0, None, 0.0
    for ep in range(1, args.epochs + 1):
        if use_mix:
            tl, ta = train_epoch_mix(model, train_dl, criterion, optimizer, device)
        else:
            tl, ta = run_epoch(model, train_dl, criterion, device, optimizer)
        vl, va = run_epoch(model, val_dl, criterion, device)
        scheduler.step()
        if va > best_acc:
            best_acc, best_state = va, copy.deepcopy(model.state_dict())
            best_train_acc = ta
        if ep % 5 == 0 or ep == 1:
            print(f"  [{name}] эпоха {ep:02d}/{args.epochs} "
                  f"train acc {ta:.3f} | val acc {va:.3f}")

    model.load_state_dict(best_state)
    y_true, y_pred, probs = predict_all(model, test_dl, device)
    return dict(name=name, best_val=best_acc, train_acc=best_train_acc,
                test_acc=float((y_true == y_pred).mean()),
                y_true=y_true, y_pred=y_pred, probs=probs, test_ds=test_ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="папка с классами")
    ap.add_argument("--model", default="cnn", choices=["cnn", "resnet18"])
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*", help="запустить только указанные эксперименты")
    ap.add_argument("--out_dir", default="results_lab2")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", device)

    root = args.data_dir
    classes = datasets.ImageFolder(root).classes
    n = len(datasets.ImageFolder(root))
    idx = split_indices(n)
    print(f"Классов: {len(classes)} {classes}")
    print(f"train={len(idx[0])} val={len(idx[1])} test={len(idx[2])}")

    tfs = make_train_transforms(args.img_size)
    if args.only:
        tfs = {k: v for k, v in tfs.items() if k in args.only}

    results = []
    for name, (tf, use_mix) in tfs.items():
        print(f"\n=== Эксперимент: {name} ===")
        results.append(run_experiment(name, tf, use_mix, args, root, idx, device, classes))
        r = results[-1]
        print(f"  -> best val {r['best_val']:.4f} | test {r['test_acc']:.4f}")

    base = next((r for r in results if r["name"] == "baseline"), None)
    print("\n" + "=" * 74)
    print(f"{'Эксперимент':<12}{'Train acc':>11}{'Val acc':>10}{'Test acc':>10}"
          f"{'Разрыв':>10}{'vs baseline':>13}")
    for r in results:
        gap = r["train_acc"] - r["best_val"]
        diff = f"{(r['test_acc'] - base['test_acc']) * 100:+.1f} п.п." if base else "-"
        print(f"{r['name']:<12}{r['train_acc']:>11.4f}{r['best_val']:>10.4f}"
              f"{r['test_acc']:>10.4f}{gap:>10.4f}{diff:>13}")

    with open(os.path.join(args.out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "train_acc", "best_val_acc", "test_acc"])
        for r in results:
            w.writerow([r["name"], f"{r['train_acc']:.4f}",
                        f"{r['best_val']:.4f}", f"{r['test_acc']:.4f}"])

    best = max(results, key=lambda r: r["test_acc"])
    print(f"\nЛучшая конфигурация: {best['name']} (test acc {best['test_acc']:.4f})\n")
    print(classification_report(best["y_true"], best["y_pred"], target_names=classes, digits=3))
    print_confusion(best["y_true"], best["y_pred"], classes)
    print_examples(best["test_ds"], best["y_true"], best["y_pred"], best["probs"],
                   classes, n=10, title="Примеры классификации (случайные):")
    print_examples(best["test_ds"], best["y_true"], best["y_pred"], best["probs"],
                   classes, n=10, only_errors=True, title="Примеры ошибок:")
    print(f"\nТаблица сохранена: {args.out_dir}/summary.csv")


if __name__ == "__main__":
    main()