import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, models, transforms

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


def get_path(ds, i):
    if isinstance(ds, Subset):
        return ds.dataset.samples[ds.indices[i]][0]
    return ds.samples[i][0]


def build_datasets(data_dir: str, img_size: int, val_frac=0.15, test_frac=0.15):
    root = Path(data_dir)
    train_tf, eval_tf = get_transforms(img_size)

    if (root / "train").is_dir() and (root / "val").is_dir():
        train_ds = datasets.ImageFolder(root / "train", train_tf)
        val_ds = datasets.ImageFolder(root / "val", eval_tf)
        test_dir = root / "test"
        test_ds = (datasets.ImageFolder(test_dir, eval_tf)
                   if test_dir.is_dir() else val_ds)
        return train_ds, val_ds, test_ds, train_ds.classes

    full_train = datasets.ImageFolder(root, train_tf)
    full_eval = datasets.ImageFolder(root, eval_tf)
    n = len(full_train)
    n_val, n_test = int(n * val_frac), int(n * test_frac)
    n_train = n - n_val - n_test
    g = torch.Generator().manual_seed(42)
    idx_train, idx_val, idx_test = random_split(range(n), [n_train, n_val, n_test], g)
    return (Subset(full_train, idx_train.indices),
            Subset(full_eval, idx_val.indices),
            Subset(full_eval, idx_test.indices),
            full_train.classes)


class SimpleCNN(nn.Module):

    def __init__(self, num_classes: int):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name: str, num_classes: int, pretrained: bool):
    if name == "cnn":
        return SimpleCNN(num_classes)
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(f"Неизвестная модель: {name}")

def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    ys, preds, probs = [], [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1).cpu()
        probs.append(p)
        preds.append(p.argmax(1))
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(preds).numpy(), torch.cat(probs).numpy()


def print_confusion(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    w = max(len(c) for c in classes) + 2
    print("\nМатрица ошибок (строки - истина, столбцы - предсказание):")
    print(" " * w + "".join(c.ljust(w) for c in classes))
    for i, c in enumerate(classes):
        print(c.ljust(w) + "".join(str(v).ljust(w) for v in cm[i]))


def print_examples(dataset, y_true, y_pred, probs, classes, n=10,
                   only_errors=False, title=""):
    idx = np.where(y_true != y_pred)[0] if only_errors else np.arange(len(y_true))
    if len(idx) == 0:
        print(f"\n[{title}] нет примеров")
        return
    idx = np.random.choice(idx, size=min(n, len(idx)), replace=False)
    print(f"\n{title}")
    print(f"{'Файл':<28}{'Истина':<12}{'Предсказ.':<12}{'Увер.':<8}Итог")
    for i in idx:
        name = os.path.basename(get_path(dataset, int(i)))
        ok = "верно" if y_true[i] == y_pred[i] else "ОШИБКА"
        print(f"{name:<28}{classes[y_true[i]]:<12}{classes[y_pred[i]]:<12}"
              f"{probs[i, y_pred[i]]:<8.0%}{ok}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="папка с датасетом")
    ap.add_argument("--model", default="cnn", choices=["cnn", "resnet18"])
    ap.add_argument("--pretrained", action="store_true", help="предобученные веса (resnet18)")
    ap.add_argument("--img_size", type=int, default=128)     # размер картинок
    ap.add_argument("--batch_size", type=int, default=32)    # картинок за раз
    ap.add_argument("--epochs", type=int, default=5)        # число эпох
    ap.add_argument("--lr", type=float, default=1e-3)        # скорость обучения
    ap.add_argument("--out_dir", default="results")          # куда сохранить модель
    ap.add_argument("--workers", type=int, default=2)        # потоки чтения данных
    args = ap.parse_args()

    set_seed()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", device)

    train_ds, val_ds, test_ds, classes = build_datasets(args.data_dir, args.img_size)
    print(f"Классов: {len(classes)} {classes}")
    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")
    mk = lambda ds, sh: DataLoader(ds, args.batch_size, shuffle=sh, num_workers=args.workers)
    train_dl, val_dl, test_dl = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False)

    model = build_model(args.model, len(classes), args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc, ckpt = 0.0, os.path.join(args.out_dir, "best_model.pt")

    for epoch in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, train_dl, criterion, device, optimizer)
        vl, va = run_epoch(model, val_dl, criterion, device)
        scheduler.step()  # проверяемся
        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), ckpt)
        print(f"Эпоха {epoch:02d}/{args.epochs} | "
              f"train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}")

    model.load_state_dict(torch.load(ckpt, map_location=device))
    y_true, y_pred, probs = predict_all(model, test_dl, device)
    print(f"\nTest accuracy: {(y_true == y_pred).mean():.4f}\n")
    print(classification_report(y_true, y_pred, target_names=classes, digits=3))

    print_confusion(y_true, y_pred, classes)
    print_examples(test_ds, y_true, y_pred, probs, classes, n=10,
                   title="Примеры классификации (случайные):")
    print_examples(test_ds, y_true, y_pred, probs, classes, n=10,
                   only_errors=True, title="Примеры ошибок:")
    print(f"\nЛучшая модель сохранена: {ckpt}")


if __name__ == "__main__":
    main()