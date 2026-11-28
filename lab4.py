import argparse
import copy
import os
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision.transforms import InterpolationMode

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PALETTE = np.array([[230, 60, 60], [60, 160, 230], [250, 220, 60], [80, 200, 120],
                    [180, 100, 220], [255, 140, 0], [0, 200, 200], [120, 120, 120]], dtype=np.uint8)


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def joint_transform(img, mask, size, augment, fill):
    img = TF.resize(img, [size, size], InterpolationMode.BILINEAR)
    mask = TF.resize(mask, [size, size], InterpolationMode.NEAREST)
    if augment:
        if random.random() < 0.5:
            img, mask = TF.hflip(img), TF.hflip(mask)
        angle = random.uniform(-15, 15)
        img = TF.rotate(img, angle, InterpolationMode.BILINEAR)
        mask = TF.rotate(mask, angle, InterpolationMode.NEAREST, fill=fill)
        img = TF.adjust_brightness(img, random.uniform(0.8, 1.2))
        img = TF.adjust_contrast(img, random.uniform(0.8, 1.2))
    img = TF.normalize(TF.to_tensor(img), MEAN, STD)
    mask = torch.from_numpy(np.array(mask)).long()
    return img, mask

def double_conv(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, n_classes, base=32):
        super().__init__()
        b = base
        self.d1, self.d2 = double_conv(3, b), double_conv(b, 2 * b)
        self.d3, self.d4 = double_conv(2 * b, 4 * b), double_conv(4 * b, 8 * b)
        self.mid = double_conv(8 * b, 16 * b)
        self.pool = nn.MaxPool2d(2)
        self.up4, self.u4 = nn.ConvTranspose2d(16 * b, 8 * b, 2, stride=2), double_conv(16 * b, 8 * b)
        self.up3, self.u3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, stride=2), double_conv(8 * b, 4 * b)
        self.up2, self.u2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, stride=2), double_conv(4 * b, 2 * b)
        self.up1, self.u1 = nn.ConvTranspose2d(2 * b, b, 2, stride=2), double_conv(2 * b, b)
        self.out = nn.Conv2d(b, n_classes, 1)

    def forward(self, x):
        c1 = self.d1(x)
        c2 = self.d2(self.pool(c1))
        c3 = self.d3(self.pool(c2))
        c4 = self.d4(self.pool(c3))
        m = self.mid(self.pool(c4))
        x = self.u4(torch.cat([self.up4(m), c4], 1))
        x = self.u3(torch.cat([self.up3(x), c3], 1))
        x = self.u2(torch.cat([self.up2(x), c2], 1))
        x = self.u1(torch.cat([self.up1(x), c1], 1))
        return self.out(x)

def dice_loss(logits, target, n_classes):
    probs = torch.softmax(logits, 1)
    onehot = F.one_hot(target, n_classes).permute(0, 3, 1, 2).float()
    inter = (probs * onehot).sum((0, 2, 3))
    union = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    return 1 - ((2 * inter + 1) / (union + 1)).mean()


def seg_loss(logits, target, n_classes):
    return F.cross_entropy(logits, target) + dice_loss(logits, target, n_classes)


def update_conf(conf, pred, target, n):
    k = (target >= 0) & (target < n)
    conf += torch.bincount(n * target[k] + pred[k], minlength=n * n).reshape(n, n).cpu()


def metrics_from_conf(conf):
    conf = conf.double()
    tp = conf.diag()
    union = conf.sum(0) + conf.sum(1) - tp
    iou = tp / union.clamp(min=1)
    dice = 2 * tp / (conf.sum(0) + conf.sum(1)).clamp(min=1)
    return dict(iou=iou.numpy(), dice=dice.numpy(), miou=iou.mean().item(),
                pix_acc=(tp.sum() / conf.sum()).item())

def run_epoch(model, loader, device, n_classes, optimizer=None):
    train = optimizer is not None
    model.train(train)
    conf = torch.zeros(n_classes, n_classes, dtype=torch.long)
    tot, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = seg_loss(out, y, n_classes)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            tot += loss.item() * x.size(0); n += x.size(0)
            update_conf(conf, out.argmax(1), y, n_classes)
    m = metrics_from_conf(conf)
    m["loss"] = tot / n
    m["conf"] = conf.numpy()
    return m


@torch.no_grad()
def predict_dataset(model, ds, device, n_classes, batch=16):
    model.eval()
    preds, accs = [], []
    for i in range(0, len(ds), batch):
        items = [ds[j] for j in range(i, min(i + batch, len(ds)))]
        x = torch.stack([a for a, _ in items]).to(device)
        y = torch.stack([b for _, b in items])
        p = model(x).argmax(1).cpu()
        preds.append(p)
        accs.extend((p == y).float().mean((1, 2)).tolist())
    return torch.cat(preds), np.array(accs)

def denorm(t):
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    return (t.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def colorize(mask):
    return PALETTE[np.asarray(mask) % len(PALETTE)]


def plot_history(h, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ep = range(1, len(h["train_loss"]) + 1)
    ax[0].plot(ep, h["train_loss"], label="train"); ax[0].plot(ep, h["val_loss"], label="val")
    ax[0].set(title="Loss (CE + Dice)", xlabel="Эпоха")
    ax[1].plot(ep, h["val_miou"], color="C2"); ax[1].set(title="Val mIoU", xlabel="Эпоха")
    ax[2].plot(ep, h["val_pix"], color="C3"); ax[2].set(title="Val pixel accuracy", xlabel="Эпоха")
    ax[0].legend()
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_loss(h, path, best_epoch=None):
    """Отдельный график потерь по эпохам: train и val. Вертикальная линия - выбранная лучшая эпоха."""
    ep = list(range(1, len(h["train_loss"]) + 1))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ep, h["train_loss"], marker="o", label="train loss")
    ax.plot(ep, h["val_loss"], marker="o", label="val loss")
    if best_epoch:
        ax.axvline(best_epoch, color="gray", linestyle="--", label=f"лучшая эпоха ({best_epoch})")
    ax.set(title="Потери по эпохам (CE + Dice)", xlabel="Эпоха", ylabel="Loss")
    ax.set_xticks(ep if len(ep) <= 20 else ep[::max(1, len(ep) // 15)])
    ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_examples(ds, preds, idxs, classes, path, title):
    fig, axes = plt.subplots(len(idxs), 4, figsize=(11, 2.8 * len(idxs)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idxs):
        img, gt = ds[int(i)]
        im = denorm(img)
        pr = preds[int(i)].numpy()
        overlay = 0.55 * im + 0.45 * colorize(pr) / 255.0
        for c, (pic, ttl) in enumerate([(im, "Фото"), (colorize(gt.numpy()), "Истина"),
                                        (colorize(pr), "Предсказание"), (overlay, "Наложение")]):
            axes[r, c].imshow(pic); axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(ttl, fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[k] / 255.0) for k in range(len(classes))]
    fig.legend(handles, classes, loc="lower center", ncol=len(classes))
    fig.suptitle(title)
    plt.tight_layout(rect=(0, 0.04, 1, 0.97)); plt.savefig(path, dpi=150); plt.close()


def plot_class_metrics(m, classes, path):
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x - 0.2, m["iou"], 0.4, label="IoU"); ax.bar(x + 0.2, m["dice"], 0.4, label="Dice")
    ax.set_xticks(x); ax.set_xticklabels(classes); ax.set_ylim(0, 1)
    ax.set_title("Качество по классам (test)"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_confusion(conf, classes, path):
    cm = conf / conf.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)),
           xticklabels=classes, yticklabels=classes,
           xlabel="Предсказано", ylabel="Истина", title="Матрица ошибок по пикселям (доли)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def make_pseudo_mask(img_rgb):
    h, w = img_rgb.shape[:2]
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (H >= 35) & (H <= 85)
    flowerish = ((S > 70) & (V > 50) & (~green)) | ((S < 45) & (V > 190))

    y0, y1, x0, x1 = int(.15 * h), int(.85 * h), int(.15 * w), int(.85 * w)
    center = np.zeros((h, w), bool)
    center[y0:y1, x0:x1] = True
    m = max(2, int(0.06 * min(h, w)))

    def init_mask(fg_candidates):
        gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
        gc[:m, :] = cv2.GC_BGD; gc[-m:, :] = cv2.GC_BGD
        gc[:, :m] = cv2.GC_BGD; gc[:, -m:] = cv2.GC_BGD
        gc[fg_candidates] = cv2.GC_PR_FGD
        return gc

    cand = center & flowerish
    if cand.mean() < 0.02:
        cand = center
    gc = init_mask(cand)
    try:
        bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
        cv2.grabCut(img_rgb[..., ::-1].copy(), gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
        fg = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    except cv2.error:
        fg = cand
    k = np.ones((5, 5), np.uint8)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    if fg.mean() < 0.02 or fg.mean() > 0.95:
        fg = cand.astype(np.uint8)
    return fg.astype(np.uint8)


def build_masks(samples, mask_dir, size, binary):
    os.makedirs(mask_dir, exist_ok=True)
    paths = []
    for i, (path, label) in enumerate(samples):
        mp = os.path.join(mask_dir, f"{i:05d}.png")
        if not os.path.exists(mp):
            img = np.array(Image.open(path).convert("RGB").resize((size, size)))
            fg = make_pseudo_mask(img)
            mask = fg * (1 if binary else (label + 1))
            Image.fromarray(mask.astype(np.uint8)).save(mp)
        paths.append(mp)
        if (i + 1) % 500 == 0:
            print(f"  масок создано: {i + 1}/{len(samples)}")
    return paths


class FlowersSeg(Dataset):
    def __init__(self, img_paths, mask_paths, size, augment):
        self.imgs, self.masks, self.size, self.augment = img_paths, mask_paths, size, augment

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = Image.open(self.imgs[i]).convert("RGB")
        mask = Image.open(self.masks[i])
        return joint_transform(img, mask, self.size, self.augment, fill=0)

def plot_mask_preview(samples, mask_paths, path, n=8):
    idx = np.random.RandomState(1).choice(len(samples), n, replace=False)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 4.8))
    for c, i in enumerate(idx):
        img = Image.open(samples[i][0]).convert("RGB")
        mask = np.array(Image.open(mask_paths[i]))
        img = np.array(img.resize(mask.shape[::-1]))
        axes[0, c].imshow(img); axes[0, c].axis("off")
        axes[1, c].imshow(0.55 * img / 255.0 + 0.45 * colorize(mask) / 255.0); axes[1, c].axis("off")
    axes[0, 0].set_title("Фото", loc="left"); axes[1, 0].set_title("Псевдо-маска", loc="left")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="папка Flowers (классы в подпапках)")
    ap.add_argument("--binary", action="store_true", help="2 класса (фон/цветок) вместо 6 (фон + 5 видов)")
    ap.add_argument("--size", type=int, default=128, help="сторона картинки (кратна 16)")
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_samples", type=int, default=None, help="взять не больше N фото (быстрее на CPU)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out_dir", default="results_lab4_flowers")
    args = ap.parse_args()

    set_seed()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", device)

    base = datasets.ImageFolder(args.data_dir)
    rng = np.random.RandomState(42)
    order = rng.permutation(len(base.samples))
    if args.max_samples:
        order = order[:args.max_samples]
    samples = [base.samples[i] for i in order]
    classes = (["фон", "цветок"] if args.binary else ["фон"] + list(base.classes))
    n_classes = len(classes)
    print(f"Фото: {len(samples)}; классы пикселей: {classes}")

    tag = "binary" if args.binary else "species"
    mask_dir = os.path.join(args.out_dir, f"masks_{args.size}_{tag}_{len(samples)}")
    print("Создаю псевдо-маски (GrabCut)...")
    mask_paths = build_masks(samples, mask_dir, args.size, args.binary)
    plot_mask_preview(samples, mask_paths, os.path.join(args.out_dir, "pseudo_masks_preview.png"))
    print("Превью масок: pseudo_masks_preview.png")

    n = len(samples)
    n_val = n_te = int(0.15 * n)
    imgs = [s[0] for s in samples]
    sl = lambda a, b: (imgs[a:b], mask_paths[a:b])
    train_ds = FlowersSeg(*sl(n_val + n_te, n), args.size, True)
    val_ds = FlowersSeg(*sl(0, n_val), args.size, False)
    test_ds = FlowersSeg(*sl(n_val, n_val + n_te), args.size, False)
    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")
    mk = lambda ds, sh: DataLoader(ds, args.batch_size, shuffle=sh, num_workers=args.workers)
    train_dl, val_dl, test_dl = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False)

    model = UNet(n_classes, args.base).to(device)
    print(f"Параметров в модели: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    hist = {k: [] for k in ("train_loss", "val_loss", "val_miou", "val_pix")}
    best, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        tr = run_epoch(model, train_dl, device, n_classes, opt)
        va = run_epoch(model, val_dl, device, n_classes)
        sched.step()
        for k, v in zip(hist, (tr["loss"], va["loss"], va["miou"], va["pix_acc"])):
            hist[k].append(v)
        if va["miou"] > best:
            best, best_state = va["miou"], copy.deepcopy(model.state_dict())
        print(f"Эпоха {ep:02d}/{args.epochs} | train loss {tr['loss']:.4f} | "
              f"val loss {va['loss']:.4f} mIoU {va['miou']:.4f} pixAcc {va['pix_acc']:.4f}")

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(args.out_dir, "best_unet.pt"))
    te = run_epoch(model, test_dl, device, n_classes)
    print(f"\nTEST (относительно псевдо-масок): pixel accuracy {te['pix_acc']:.4f} | mIoU {te['miou']:.4f}")
    for c, i, d in zip(classes, te["iou"], te["dice"]):
        print(f"  {c:<12} IoU {i:.3f}  Dice {d:.3f}")

    preds, accs = predict_dataset(model, test_ds, device, n_classes)
    rand_idx = np.random.RandomState(0).choice(len(test_ds), min(5, len(test_ds)), replace=False)
    worst_idx = np.argsort(accs)[:min(4, len(test_ds))]
    plot_history(hist, os.path.join(args.out_dir, "training_curves.png"))
    best_ep = int(np.argmax(hist["val_miou"])) + 1
    plot_loss(hist, os.path.join(args.out_dir, "loss_per_epoch.png"), best_ep)
    plot_examples(test_ds, preds, rand_idx, classes,
                  os.path.join(args.out_dir, "examples_random.png"), "Примеры сегментации цветов (test)")
    plot_examples(test_ds, preds, worst_idx, classes,
                  os.path.join(args.out_dir, "examples_worst.png"), "Худшие результаты (test)")
    plot_class_metrics(te, classes, os.path.join(args.out_dir, "class_metrics.png"))
    plot_confusion(te["conf"], classes, os.path.join(args.out_dir, "confusion_pixels.png"))
    print(f"Результаты сохранены в: {args.out_dir}/")


if __name__ == "__main__":
    main()