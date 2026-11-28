import argparse
import copy
import csv
import math
import os
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

PAD, START, END, UNK = 0, 1, 2, 3
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SINGULAR = {"roses": "rose", "sunflowers": "sunflower", "tulips": "tulip", "daisies": "daisy",
            "dandelions": "dandelion"}

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


COLOR_BINS = [("red", 0, 15), ("orange", 15, 40), ("yellow", 40, 70), ("blue", 170, 260),
              ("purple", 260, 300), ("pink", 300, 345), ("red", 345, 360)]
COLOR_WORDS = {"red", "orange", "yellow", "blue", "purple", "pink", "white", "green"}


def analyze_colors(path):
    img = Image.open(path).convert("RGB").resize((96, 96))
    hsv = np.array(img.convert("HSV")).astype(np.float32)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1], hsv[..., 2]
    green = (h >= 70) & (h < 170)
    white = (s < 50) & (v > 190)
    colored = (s >= 70) & (v >= 60) & (~green)
    flower = white | colored
    c0, c1 = int(96 * 0.2), int(96 * 0.8)
    counts = {"white": int(white[c0:c1, c0:c1].sum())}
    for name, lo, hi in COLOR_BINS:
        counts[name] = counts.get(name, 0) + int(((h >= lo) & (h < hi) & colored)[c0:c1, c0:c1].sum())
    frac = float(flower.mean())
    if sum(counts.values()) < 0.01 * 96 * 96:
        return "green", "", frac
    color = max(counts, key=counts.get)
    sat = float(s[colored].mean()) if colored.any() and color != "white" else 128.0
    adj = "vivid" if sat > 170 else ("pale" if sat < 100 else "")
    return color, adj, frac


def make_caption(noun, color, adj, frac, rng):
    art = lambda w: "an" if w[0] in "aeiou" else "a"
    cw = f"{adj} {color}".strip()
    comp = "in a close-up shot" if frac > 0.35 else ("among green leaves" if frac < 0.10 else "in nature")
    t = rng.randint(0, 4)
    if t == 0:
        return f"{art(cw)} {cw} {noun}"
    if t == 1:
        return f"{art(cw)} {cw} {noun} {comp}"
    if t == 2:
        return f"this is a photo of {art(color)} {color} {noun}"
    if t == 3:
        return f"{color} {noun} with green leaves"
    return f"a beautiful {color} {noun}"


def build_captions(samples, classes, out_dir):
    rows, rng = [], random.Random(42)
    for i, (path, y) in enumerate(samples):
        noun = SINGULAR.get(classes[y], classes[y])
        color, adj, frac = analyze_colors(path)
        rows.append(dict(path=path, label=y, noun=noun, color=color,
                         caption=make_caption(noun, color, adj, frac, rng)))
        if (i + 1) % 1000 == 0:
            print(f"  описаний создано: {i + 1}/{len(samples)}")
    with open(os.path.join(out_dir, "captions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return rows

def build_vocab(captions):
    words = sorted({w for c in captions for w in c.split()})
    itos = ["<pad>", "<start>", "<end>", "<unk>"] + words
    return {w: i for i, w in enumerate(itos)}, itos

def encode(caption, stoi, max_len):
    ids = [START] + [stoi.get(w, UNK) for w in caption.split()] + [END]
    return ids + [PAD] * (max_len - len(ids))


@torch.no_grad()
def extract_features(data_dir, img_size, pretrained, device, workers, cache):
    if os.path.exists(cache):
        return torch.load(cache)
    tf = transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    ds = datasets.ImageFolder(data_dir, tf)
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    enc = models.resnet18(weights=weights)
    enc.fc = nn.Identity()
    enc.eval().to(device)
    feats = []
    for i, (x, _) in enumerate(DataLoader(ds, 64, shuffle=False, num_workers=workers)):
        feats.append(enc(x.to(device)).cpu())
        if i % 10 == 0:
            print(f"  признаки: батч {i + 1}/{math.ceil(len(ds) / 64)}")
    feats = torch.cat(feats)
    torch.save(feats, cache)
    return feats

class CaptionDecoder(nn.Module):

    def __init__(self, vocab, feat=512, emb=128, hid=256, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.init_h, self.init_c = nn.Linear(feat, hid), nn.Linear(feat, hid)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(hid, vocab)

    def _init(self, feats):
        return torch.tanh(self.init_h(feats)).unsqueeze(0), torch.tanh(self.init_c(feats)).unsqueeze(0)

    def forward(self, feats, seq):
        out, _ = self.lstm(self.drop(self.emb(seq)), self._init(feats))
        return self.fc(self.drop(out))

    @torch.no_grad()
    def generate(self, feats, max_len=16, temperature=0.0):
        B = feats.size(0)
        state = self._init(feats)
        tok = torch.full((B, 1), START, dtype=torch.long, device=feats.device)
        outs, done = [], torch.zeros(B, dtype=torch.bool, device=feats.device)
        for _ in range(max_len):
            o, state = self.lstm(self.emb(tok), state)
            logits = self.fc(o[:, -1])
            if temperature <= 0:
                nxt = logits.argmax(1)
            else:
                nxt = torch.multinomial(torch.softmax(logits / temperature, 1), 1).squeeze(1)
            outs.append(nxt); done |= nxt == END; tok = nxt.unsqueeze(1)
            if done.all():
                break
        return torch.stack(outs, 1)


def decode(ids, itos):
    words = []
    for i in ids.tolist():
        if i == END:
            break
        if i not in (PAD, START):
            words.append(itos[i])
    return " ".join(words)

def caption_metrics(gen_caps, rows):
    sp = [r["noun"] in g.split() for g, r in zip(gen_caps, rows)]
    co = [r["color"] in set(g.split()) for g, r in zip(gen_caps, rows)]
    return dict(species=float(np.mean(sp)), color=float(np.mean(co)),
                both=float(np.mean([a and b for a, b in zip(sp, co)])),
                sp_list=sp, co_list=co)

@torch.no_grad()
def eval_loss(model, feats, seqs, device, bs=256):
    model.eval()
    crit = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    tot, n = 0.0, 0
    for i in range(0, len(feats), bs):
        f, s = feats[i:i + bs].to(device), seqs[i:i + bs].to(device)
        out = model(f, s[:, :-1])
        tot += crit(out.reshape(-1, out.size(-1)), s[:, 1:].reshape(-1)).item()
        n += (s[:, 1:] != PAD).sum().item()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="папка Flowers (классы в подпапках)")
    ap.add_argument("--no_pretrained", action="store_true", help="не использовать предобученный ResNet18")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out_dir", default="results_lab3_flowers")
    args = ap.parse_args()

    set_seed()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", device)

    base = datasets.ImageFolder(args.data_dir)
    classes, samples = base.classes, base.samples
    print(f"Фото: {len(samples)}, классы: {classes}")

    print("Создаю эталонные описания по фото...")
    rows = build_captions(samples, classes, args.out_dir)
    for r in rows[:5]:
        print("  ", os.path.basename(r["path"]), "->", r["caption"])

    stoi, itos = build_vocab([r["caption"] for r in rows])
    max_len = max(len(r["caption"].split()) for r in rows) + 2
    seqs = torch.tensor([encode(r["caption"], stoi, max_len) for r in rows])
    print(f"Словарь: {len(itos)} слов; максимальная длина описания: {max_len} токенов")

    print("Извлекаю признаки изображений (один раз)...")
    feats = extract_features(args.data_dir, args.img_size, not args.no_pretrained, device,
                             args.workers, os.path.join(args.out_dir, f"features_{args.img_size}.pt"))

    rng = np.random.RandomState(42)
    idx = rng.permutation(len(rows))
    n_val = n_te = int(0.15 * len(rows))
    va, te, tr = idx[:n_val], idx[n_val:n_val + n_te], idx[n_val + n_te:]
    print(f"train={len(tr)} val={len(va)} test={len(te)}")

    model = CaptionDecoder(len(itos), feats.size(1), args.emb, args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    crit = nn.CrossEntropyLoss(ignore_index=PAD)          # паддинг в ошибке не учитываем

    hist = {k: [] for k in ("train_loss", "val_loss", "val_species", "val_color")}
    best, best_state = float("inf"), None
    rows_val = [rows[i] for i in va]
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(tr)
        tot, n = 0.0, 0
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            f, s = feats[b].to(device), seqs[b].to(device)
            out = model(f, s[:, :-1])
            loss = crit(out.reshape(-1, out.size(-1)), s[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b); n += len(b)
        sched.step()
        vl = eval_loss(model, feats[va], seqs[va], device)
        model.eval()
        gen = model.generate(feats[va].to(device))
        vm = caption_metrics([decode(g, itos) for g in gen.cpu()], rows_val)
        for k, v in zip(hist, (tot / n, vl, vm["species"], vm["color"])):
            hist[k].append(v)
        if vl < best:
            best, best_state = vl, copy.deepcopy(model.state_dict())
        print(f"Эпоха {ep:02d}/{args.epochs} | train loss {tot / n:.3f} | val loss {vl:.3f} "
              f"(ppl {math.exp(vl):.2f}) | верный вид {vm['species']:.3f} цвет {vm['color']:.3f}")

    model.load_state_dict(best_state)
    torch.save({"model": best_state, "itos": itos}, os.path.join(args.out_dir, "best_decoder.pt"))
    model.eval()
    rows_te = [rows[i] for i in te]
    ft = feats[te].to(device)
    greedy = [decode(g, itos) for g in model.generate(ft).cpu()]
    sampled = [decode(g, itos) for g in model.generate(ft, temperature=0.8).cpu()]
    m = caption_metrics(greedy, rows_te)
    print(f"\nTEST: perplexity {math.exp(eval_loss(model, feats[te], seqs[te], device)):.2f}")
    print(f"  верно назван вид цветка: {m['species']:.3f}")
    print(f"  верно назван цвет:       {m['color']:.3f}")
    print(f"  оба сразу:               {m['both']:.3f}")
    print(f"  разных описаний (жадно): {len(set(greedy))}; (сэмплинг): {len(set(sampled))}")
    print("\nПримеры (эталон | модель):")
    for r, g in list(zip(rows_te, greedy))[:10]:
        print(f"  {r['caption']:<45} | {g}")

    labs = np.array([r["label"] for r in rows_te])
    sp, co = np.array(m["sp_list"]), np.array(m["co_list"])
    print("\nТочность слов в описаниях по классам (test):")
    for k, c in enumerate(classes):
        print(f"  {c:<12} вид {sp[labs == k].mean():.3f}  цвет {co[labs == k].mean():.3f}")

    with open(os.path.join(args.out_dir, "test_captions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["file", "reference", "generated_greedy", "generated_sampled"])
        for r, g, s in zip(rows_te, greedy, sampled):
            w.writerow([os.path.basename(r["path"]), r["caption"], g, s])

    print(f"Результаты сохранены в: {args.out_dir}/")


if __name__ == "__main__":
    main()