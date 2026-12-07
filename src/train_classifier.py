"""CNN veya ResNet18 sınıflandırıcısını GTSRB üzerinde eğitir ve test eder.

Kullanım:
  python src/train_classifier.py --model cnn
  python src/train_classifier.py --model cnn --clahe
  python src/train_classifier.py --model resnet18 --clahe

Çıktılar:
  models/<isim>.pt                       - en iyi doğrulama ağırlıkları
  outputs/classification/<isim>/         - metrics.json, egitim.png, karmasiklik.png,
                                           hatalar.png, sinif_raporu.txt
"""
import argparse
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from classes import CLASS_NAMES, NUM_CLASSES, NUM_CLASSES_EXT, NUM_CLASSES_TR, REJECT_CLASS, TR_FIRST, UNKNOWN_CLASS
from models import INPUT_SIZE, build_model
from preprocess import load_cache

ROOT = Path(__file__).resolve().parent.parent
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet normalizasyonu (her iki modelde de aynı ölçek kullanılır)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


# --------------------------------------------------------------------------- #
# GPU üzerinde toplu veri artırma
# --------------------------------------------------------------------------- #
def to_tensor(x_uint8):
    """(N,H,W,3) uint8 -> (N,3,H,W) float, [0,1]"""
    return x_uint8.permute(0, 3, 1, 2).float().div_(255)


def augment(x):
    """Her örneğe ayrı rastgele afin dönüşüm + parlaklık/kontrast değişimi.

    YATAY ÇEVİRME YOK: 'sola dönülmez' çevrilince 'sağa dönülmez' olur.
    """
    n = x.shape[0]
    ang = (torch.rand(n, device=DEV) - 0.5) * 2 * math.radians(15)      # ±15°
    scale = 1 + (torch.rand(n, device=DEV) - 0.5) * 0.2                 # 0.9 - 1.1
    shear = (torch.rand(n, device=DEV) - 0.5) * 0.2                     # hafif eğme
    tx = (torch.rand(n, device=DEV) - 0.5) * 0.2                        # ±%10 kaydırma
    ty = (torch.rand(n, device=DEV) - 0.5) * 0.2
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([
        torch.stack([cos, -sin + shear, tx], 1),
        torch.stack([sin, cos, ty], 1),
    ], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    b = 1 + (torch.rand(n, 1, 1, 1, device=DEV) - 0.5) * 0.6            # parlaklık ±%30
    c = 1 + (torch.rand(n, 1, 1, 1, device=DEV) - 0.5) * 0.6            # kontrast ±%30
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * c + mean) * b
    return x.clamp_(0, 1)


def normalize(x):
    return (x - MEAN) / STD


# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict(model, X, bs=1024):
    model.eval()
    preds = []
    for i in range(0, len(X), bs):
        xb = normalize(to_tensor(X[i:i + bs].to(DEV, non_blocking=True)))
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
            preds.append(model(xb).argmax(1).cpu())
    return torch.cat(preds).numpy()


def measure_speed(model, size, n=500):
    """Tek görüntü (batch=1) çıkarım süresi, ms."""
    model.eval()
    x = torch.rand(1, 3, size, size, device=DEV)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
        for _ in range(50):
            model(x)
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            model(x)
        if DEV.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def plot_history(hist, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ep = range(1, len(hist["train_loss"]) + 1)
    axes[0].plot(ep, hist["train_loss"], color="#257de0", lw=2, label="eğitim")
    axes[0].plot(ep, hist["val_loss"], color="#f47230", lw=2, label="doğrulama")
    axes[0].set_title("Kayıp", loc="left", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].legend(frameon=False)
    axes[1].plot(ep, [a * 100 for a in hist["train_acc"]], color="#257de0", lw=2, label="eğitim")
    axes[1].plot(ep, [a * 100 for a in hist["val_acc"]], color="#f47230", lw=2, label="doğrulama")
    axes[1].set_title("Doğruluk (%)", loc="left", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_confusion(y_true, y_pred, out, title):
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES)).astype(float)
    cm_norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(11, 10))
    # Sıralı (tek renk tonlu) skala; logaritmik ki küçük hatalar da görünsün
    im = ax.imshow(np.log10(cm_norm + 1e-4), cmap="Blues", vmin=-4, vmax=0)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(range(NUM_CLASSES), fontsize=6)
    ax.set_yticklabels([f"{CLASS_NAMES[i]} ({i})" for i in range(NUM_CLASSES)], fontsize=6)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.set_title(title, loc="left", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_ticks([-4, -3, -2, -1, 0])
    cb.set_ticklabels(["%0.01", "%0.1", "%1", "%10", "%100"])
    cb.set_label("Satır oranı (log ölçek)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_errors(X, y_true, y_pred, out, k=24):
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        return
    rng = np.random.default_rng(0)
    idx = rng.choice(wrong, size=min(k, len(wrong)), replace=False)
    cols = 6
    rows = math.ceil(len(idx) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(13, 2.5 * rows))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).flat, idx):
        ax.imshow(X[i])
        ax.set_title(f"Gerçek: {CLASS_NAMES[y_true[i]][:20]}\nTahmin: {CLASS_NAMES[y_pred[i]][:20]}",
                     fontsize=7)
    fig.suptitle("Yanlış sınıflandırılan test örnekleri", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    ap.add_argument("--clahe", action="store_true", help="CLAHE ön işlemesi uygula")
    ap.add_argument("--no-aug", action="store_true", help="veri artırmayı kapat")
    ap.add_argument("--reject", action="store_true",
                    help="'Levha değil' ve 'Tanınmayan levha' sınıflarını ekle (önce build_reject_data.py)")
    ap.add_argument("--tr", action="store_true",
                    help="Türkiye ek sınıflarını da ekle (önce build_reject_data.py --tr ve build_turkish_data.py)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tr-cache", default="tr",
                    help="Türkiye verisi önbelleği: tr (varsayılan) veya tr_dis (MTSD + DFG eklenmiş)")
    ap.add_argument("--suffix", default="",
                    help="model adına eklenecek son ek; yeni deneyler kullanılan modelin üzerine yazmasın")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    size = INPUT_SIZE[args.model]
    epochs = args.epochs or (30 if args.model == "cnn" else 15)
    lr = args.lr or (2e-3 if args.model == "cnn" else 1e-3)
    if args.tr:   # Türkiye sınıfları reddetme sınıflarıyla birlikte eğitilir
        args.reject = True
    name = f"{args.model}{'_clahe' if args.clahe else ''}{'_noaug' if args.no_aug else ''}{'_ret' if args.reject else ''}{'_tr' if args.tr else ''}"
    if args.seed != 42:   # tekrar deneyleri ana modelin üzerine yazmasın
        name += f"_s{args.seed}"
    name += args.suffix
    out_dir = ROOT / "outputs" / "classification" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)

    data = load_cache(size, args.clahe)
    if args.tr:
        args.reject = True
    sfx = f"{size}{'_clahe' if args.clahe else ''}"
    if args.reject:
        rj = np.load(ROOT / "data" / "cache" / f"reject{'_tr' if args.tr else ''}_{sfx}.npz")
        data["train"] = (np.concatenate([data["train"][0], rj["X_train"]]), np.concatenate([data["train"][1], rj["y_train"]]))
        data["val"] = (np.concatenate([data["val"][0], rj["X_val"]]), np.concatenate([data["val"][1], rj["y_val"]]))
        rej_val = (rj["X_val"], rj["y_val"])
    if args.tr:
        tr = np.load(ROOT / "data" / "cache" / f"{args.tr_cache}_{sfx}.npz")
        data["train"] = (np.concatenate([data["train"][0], tr["X_train"]]), np.concatenate([data["train"][1], tr["y_train"]]))
        data["val"] = (np.concatenate([data["val"][0], tr["X_val"]]), np.concatenate([data["val"][1], tr["y_val"]]))
        rf_test = (tr["X_rftest"], tr["y_rftest"])
        etu_test = (tr["X_etutest"], tr["y_etutest"]) if "X_etutest" in tr.files else None
    Xtr, ytr = (torch.from_numpy(a) for a in data["train"])
    Xva, yva = data["val"]
    Xte, yte = data["test"]
    Xva_t, Xte_t = torch.from_numpy(Xva), torch.from_numpy(Xte)
    # Eğitim seti GPU belleğine sığar (en büyüğü ~1 GB), her epoch kopyalamaya gerek yok
    Xtr_gpu, ytr_gpu = Xtr.to(DEV), ytr.to(DEV)
    print(f"[{name}] eğitim {len(ytr)}, doğrulama {len(yva)}, test {len(yte)}, giriş {size}px, cihaz {DEV}")

    model = build_model(args.model, NUM_CLASSES_TR if args.tr else NUM_CLASSES_EXT if args.reject else NUM_CLASSES).to(DEV).to(
        memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    steps = epochs * math.ceil(len(ytr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=DEV.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best_acc, best_ep = 0.0, 0
    ckpt = ROOT / "models" / f"{name}.pt"
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr_gpu), device=DEV)
        tot_loss = tot_ok = 0
        for i in range(0, len(perm), args.bs):
            b = perm[i:i + args.bs]
            xb = to_tensor(Xtr_gpu[b])
            if not args.no_aug:
                xb = augment(xb)
            xb = normalize(xb).contiguous(memory_format=torch.channels_last)
            yb = ytr_gpu[b]
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
                logits = model(xb)
                loss = crit(logits, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += loss.item() * len(b)
            tot_ok += (logits.argmax(1) == yb).sum().item()

        # doğrulama
        model.eval()
        vl = vok = 0
        with torch.no_grad():
            for i in range(0, len(yva), 1024):
                xb = normalize(to_tensor(Xva_t[i:i + 1024].to(DEV)))
                yb = torch.from_numpy(yva[i:i + 1024]).to(DEV)
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
                    lo = model(xb)
                vl += crit(lo.float(), yb).item() * len(yb)
                vok += (lo.argmax(1) == yb).sum().item()
        hist["train_loss"].append(tot_loss / len(ytr))
        hist["train_acc"].append(tot_ok / len(ytr))
        hist["val_loss"].append(vl / len(yva))
        hist["val_acc"].append(vok / len(yva))
        flag = ""
        if hist["val_acc"][-1] > best_acc:
            best_acc, best_ep = hist["val_acc"][-1], ep
            torch.save(model.state_dict(), ckpt)
            flag = " *"
        print(f"epoch {ep:2d}/{epochs}  kayıp {hist['train_loss'][-1]:.3f}  "
              f"eğitim %{hist['train_acc'][-1] * 100:.2f}  doğrulama %{hist['val_acc'][-1] * 100:.2f}{flag}")
    train_time = time.time() - t0

    # Test: en iyi doğrulama ağırlıklarıyla
    model.load_state_dict(torch.load(ckpt, map_location=DEV))
    y_pred = predict(model, Xte_t)
    acc = float((y_pred == yte).mean())
    f1 = float(f1_score(yte, y_pred, labels=list(range(NUM_CLASSES)), average="macro"))
    ms = measure_speed(model, size)

    metrics = {
        "model": args.model, "clahe": args.clahe, "augment": not args.no_aug,
        "input_size": size, "params": n_params, "epochs": epochs, "best_epoch": best_ep,
        "val_acc": best_acc, "test_acc": acc, "test_macro_f1": f1,
        "test_errors": int((y_pred != yte).sum()), "test_total": int(len(yte)),
        "train_time_s": round(train_time, 1), "inference_ms_batch1": round(ms, 3),
        "model_size_mb": round(ckpt.stat().st_size / 1e6, 2),
    }
    if args.reject:
        Xr, yr = rej_val
        pr = predict(model, torch.from_numpy(Xr))
        metrics.update({
            "gtsrb_yanlis_ret_orani": float((y_pred == REJECT_CLASS).mean()),
            "gtsrb_taninmayan_orani": float((y_pred == UNKNOWN_CLASS).mean()),
            "levha_degil_ret_orani": float((pr[yr == REJECT_CLASS] == REJECT_CLASS).mean()),
            "taninmayan_dogru_orani": float((pr[yr == UNKNOWN_CLASS] == UNKNOWN_CLASS).mean()),
            "ret_dogrulama_ornek": {"levha_degil": int((yr == REJECT_CLASS).sum()),
                                    "taninmayan": int((yr == UNKNOWN_CLASS).sum())},
        })
    if args.tr:
        Xf, yf = rf_test
        pf = predict(model, torch.from_numpy(Xf))
        per = {CLASS_NAMES[c]: round(float((pf[yf == c] == c).mean()), 4) for c in np.unique(yf)}
        p_va = predict(model, Xva_t)
        tr_mask = yva >= TR_FIRST
        metrics.update({
            "roboflow_test_dogruluk": float((pf == yf).mean()),
            "roboflow_test_ornek": int(len(yf)),
            "roboflow_test_sinif_bazinda": per,
            "turkiye_sinif_dogrulama": float((p_va[tr_mask] == yva[tr_mask]).mean()),
        })
        if etu_test is not None and len(etu_test[1]):
            Xe, ye = etu_test
            pe = predict(model, torch.from_numpy(Xe))
            metrics.update({
                "etu_test_dogruluk": float((pe == ye).mean()),
                "etu_test_ornek": int(len(ye)),
                "etu_test_sinif_bazinda": {CLASS_NAMES[c]: round(float((pe[ye == c] == c).mean()), 4)
                                           for c in np.unique(ye)},
            })
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    (out_dir / "sinif_raporu.txt").write_text(
        classification_report(yte, y_pred, labels=list(range(NUM_CLASSES)),
                              target_names=CLASS_NAMES[:NUM_CLASSES], digits=4),
        encoding="utf-8")
    np.save(out_dir / "test_pred.npy", y_pred)
    plot_history(hist, out_dir / "egitim.png")
    plot_confusion(yte, y_pred, out_dir / "karmasiklik.png", f"Karmaşıklık matrisi: {name}")
    plot_errors(Xte, yte, y_pred, out_dir / "hatalar.png")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
