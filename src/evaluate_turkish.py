"""Türk levhaları üzerinde "domain shift" (veri dağılımı kayması) deneyi.

A) Gerçek fotoğraflarla: fotoğrafları sınıf numarasına göre klasörlere koyun
   (numaralar src/classes.py ile aynı):
     data/turkiye/14/dur_1.jpg            <- levha mümkün olduğunca kadrajı doldursun
     data/turkiye/2/hiz50_kadikoy.jpg
   Tam sahne fotoğrafı da koyabilirsiniz: --detect verilirse levha önce YOLO ile bulunur.

     python src/evaluate_turkish.py                 # tüm sınıflandırıcıları ölç
     python src/evaluate_turkish.py --finetune      # + ResNet18'i yarısıyla ince ayarla,
                                                    #   diğer yarısında ölç

B) Sentetik veriyle (Wikimedia çizimlerinden, bkz. make_turkish_synthetic.py):
     python src/evaluate_turkish.py --dir data/turkiye_sentetik/test ^
         --train-dir data/turkiye_sentetik/egitim --finetune --out outputs/turkiye_sentetik

İnce ayardan sonra model GTSRB test setinde de ölçülür: Türk levhalarını öğrenirken
Alman levhalarını unutup unutmadığı ("catastrophic forgetting") böylece görülür.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from classes import CLASS_NAMES
from models import INPUT_SIZE, build_model, load_classifier
from preprocess import load_cache, prepare_crop
from train_classifier import DEV, augment, normalize, predict, to_tensor

ROOT = Path(__file__).resolve().parent.parent
BASE_MODELS = ("cnn", "cnn_clahe", "resnet18", "resnet18_clahe")
GROUP_LABELS = {"aynı": "Tasarım aynı", "yazı": "Yalnızca yazı tipi farklı", "farklı": "Tasarım farklı"}
GROUP_COLORS = {"aynı": "#257de0", "yazı": "#f47230", "farklı": "#00b894"}


def load_images(folder, detect=False):
    det = None
    if detect:
        from ultralytics import YOLO
        det = YOLO(str(ROOT / "models" / "yolo_1cls.pt"))
    items = []
    for d in sorted(folder.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 999):
        if not d.is_dir() or not d.name.isdigit():
            continue
        for p in sorted(d.iterdir()):
            img = cv2.imread(str(p))
            if img is None:
                continue
            if det is not None:
                r = det.predict(img, imgsz=1280, conf=0.1, verbose=False)[0]
                if len(r.boxes) == 0:
                    print(f"  levha bulunamadı: {p.name}")
                    continue
                x1, y1, x2, y2 = map(int, r.boxes.xyxy[r.boxes.conf.argmax()].tolist())
                img = img[y1:y2, x1:x2]
            items.append((p, int(d.name), cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return items


def load_model(name):
    model_name = name.split("_")[0]
    m = load_classifier(name, ROOT / "models", DEV)
    return m, INPUT_SIZE[model_name], "clahe" in name


def evaluate(name, items):
    m, size, clahe = load_model(name)
    X = torch.from_numpy(np.stack([prepare_crop(img, size, clahe) for _, _, img in items]))
    pred = predict(m, X)
    y = np.array([c for _, c, _ in items])
    return pred, y


def per_class(pred, y):
    return {int(c): float((pred[y == c] == c).mean()) for c in np.unique(y)}


def group_summary(acc_by_class, mapping):
    out = {}
    for g in GROUP_LABELS:
        cls = [c for c in acc_by_class if mapping.get(str(c), {}).get("tasarim") == g]
        if cls:
            out[g] = {"sinif_sayisi": len(cls), "dogruluk": float(np.mean([acc_by_class[c] for c in cls]))}
    return out


def gtsrb_test_acc(m):
    Xte, yte = load_cache(INPUT_SIZE["resnet18"], False)["test"]
    return float((predict(m, torch.from_numpy(Xte)) == yte).mean())


def finetune(train_items, test_items, replay, epochs=15, seed=0):
    """ResNet18'i Türk verisiyle ince ayarlar.

    replay=True: her mini-batch'in yarısı GTSRB eğitim setinden gelir; model Türk
    levhalarını öğrenirken Alman levhalarını unutmaz.
    """
    torch.manual_seed(seed)
    size = INPUT_SIZE["resnet18"]
    prep = lambda items: torch.from_numpy(np.stack([prepare_crop(img, size, False) for _, _, img in items])).to(DEV)
    Xtr, Xte = prep(train_items), prep(test_items)
    ytr = torch.tensor([c for _, c, _ in train_items], device=DEV)
    yte = np.array([c for _, c, _ in test_items])
    if replay:
        Xg, yg = load_cache(size, False)["train"]
        Xg, yg = torch.from_numpy(Xg).to(DEV), torch.from_numpy(yg).to(DEV)

    m, _, _ = load_model("resnet18")
    before = {"turkiye": float((predict(m, Xte.cpu()) == yte).mean()), "gtsrb": gtsrb_test_acc(m)}
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(epochs):
        m.train()
        # BatchNorm dondurulur: küçük ve tek kaynaklı mini-batch'lerden hesaplanan istatistikler
        # GTSRB'den öğrenilmiş ortalama/varyansı bozar ve modeli çökertir.
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
        perm = torch.randperm(len(ytr), device=DEV)
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            xb, yb = to_tensor(Xtr[b]), ytr[b]
            if replay:
                g = torch.randint(len(yg), (len(b),), device=DEV)
                xb, yb = torch.cat([xb, to_tensor(Xg[g])]), torch.cat([yb, yg[g]])
            loss = crit(m(normalize(augment(xb))), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    pred = predict(m, Xte.cpu())
    after = {"turkiye": float((pred == yte).mean()), "gtsrb": gtsrb_test_acc(m)}
    name = f"resnet18_ince_ayar_tr{'_replay' if replay else ''}.pt"   # 60 sınıflı resnet18_ret_tr ile karışmasın
    torch.save(m.state_dict(), ROOT / "models" / name)
    return {"replay": replay, "egitim": len(train_items), "test": len(test_items),
            "once": before, "sonra": after, "sinif_bazinda_sonra": per_class(pred, yte)}


def half_split(items, seed=0):
    rng = np.random.default_rng(seed)
    by_cls = {}
    for i, (_, c, _) in enumerate(items):
        by_cls.setdefault(c, []).append(i)
    tr, te = [], []
    for idx in by_cls.values():
        rng.shuffle(idx)
        k = len(idx) // 2
        tr += idx[:k]
        te += idx[k:]
    if not tr:
        raise SystemExit("İnce ayar için her sınıftan en az 2 fotoğraf gerekli.")
    return [items[i] for i in tr], [items[i] for i in te]


def plot_per_class(acc, mapping, out, title):
    cls = sorted(acc, key=lambda c: acc[c])
    fig, ax = plt.subplots(figsize=(8.5, 0.26 * len(cls) + 1.3))
    groups = [mapping.get(str(c), {}).get("tasarim", "aynı") for c in cls]
    ax.barh(range(len(cls)), [acc[c] * 100 for c in cls], height=0.7,
            color=[GROUP_COLORS[g] for g in groups])
    ax.set_yticks(range(len(cls)))
    ax.set_yticklabels([f"{CLASS_NAMES[c]} ({mapping.get(str(c), {}).get('kod', '')})" for c in cls], fontsize=7)
    for i, c in enumerate(cls):
        ax.text(acc[c] * 100 + 0.8, i, f"%{acc[c] * 100:.0f}", va="center", fontsize=6.5, color="#191919")
    ax.set_xlim(0, 112)
    ax.set_xlabel("Doğruluk (%)")
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLORS[g]) for g in GROUP_LABELS if g in groups]
    ax.legend(handles, [GROUP_LABELS[g] for g in GROUP_LABELS if g in groups], frameon=False,
              loc="lower right", fontsize=8)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "turkiye"), help="test görüntüleri klasörü")
    ap.add_argument("--train-dir", default=None, help="ince ayar için ayrı eğitim klasörü")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "turkiye"))
    ap.add_argument("--detect", action="store_true", help="tam sahne fotoğraflarında önce YOLO ile levhayı bul")
    ap.add_argument("--finetune", action="store_true")
    args = ap.parse_args()
    test_dir, out = Path(args.dir), Path(args.out)
    if not test_dir.is_absolute():
        test_dir = ROOT / test_dir
    if not out.is_absolute():
        out = ROOT / out
    if not test_dir.exists():
        raise SystemExit(f"{test_dir} bulunamadı. Fotoğrafları sınıf numarası klasörlerine koyun "
                         "(betik başındaki açıklamaya bakın).")
    out.mkdir(parents=True, exist_ok=True)
    map_file = test_dir.parent / "eslestirme.json"
    mapping = json.loads(map_file.read_text(encoding="utf-8")) if map_file.exists() else {}

    items = load_images(test_dir, args.detect)
    print(f"{len(items)} Türk levhası görüntüsü, {len({c for _, c, _ in items})} sınıf")
    results = {"modeller": {}}
    for base in BASE_MODELS:
        names = [n for n in (base, f"{base}_s1", f"{base}_s2") if (ROOT / "models" / f"{n}.pt").exists()]
        if not names:
            continue
        accs, cls_accs = [], []
        for n in names:
            pred, y = evaluate(n, items)
            accs.append(float((pred == y).mean()))
            cls_accs.append(per_class(pred, y))
            if n == "resnet18":
                conf = {}
                for t, q in zip(y, pred):
                    if t != q:
                        conf[(int(t), int(q))] = conf.get((int(t), int(q)), 0) + 1
                results["resnet18_en_sik_hatalar"] = [
                    {"gercek": CLASS_NAMES[t], "tahmin": CLASS_NAMES[q], "sayi": k}
                    for (t, q), k in sorted(conf.items(), key=lambda kv: -kv[1])[:12]]
        mean_cls = {c: float(np.mean([ca[c] for ca in cls_accs])) for c in cls_accs[0]}
        results["modeller"][base] = {
            "tekrar": len(names), "dogruluk_ort": float(np.mean(accs)), "dogruluk_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "dogruluk_her_tekrar": accs, "sinif_bazinda": mean_cls,
            "gruplar": group_summary(mean_cls, mapping) if mapping else {},
        }
        print(f"{base:16s} doğruluk %{np.mean(accs) * 100:.1f} ({len(names)} tekrar)  "
              + "  ".join(f"{g}: %{v['dogruluk'] * 100:.1f}" for g, v in results["modeller"][base]["gruplar"].items()))
    if "resnet18" in results["modeller"]:
        plot_per_class(results["modeller"]["resnet18"]["sinif_bazinda"], mapping, out / "sinif_bazinda.png",
                       "ResNet18: Türk levhalarında sınıf bazında doğruluk (ince ayar öncesi)")

    if args.finetune:
        if args.train_dir:
            tdir = Path(args.train_dir)
            train_items, test_items = load_images(tdir if tdir.is_absolute() else ROOT / tdir), items
        else:
            train_items, test_items = half_split(items)
        results["ince_ayar"] = []
        for replay in (False, True):
            ft = finetune(train_items, test_items, replay)
            if mapping:
                ft["gruplar_sonra"] = group_summary(ft["sinif_bazinda_sonra"], mapping)
            results["ince_ayar"].append(ft)
            print(f"İnce ayar (GTSRB tekrarı {'açık' if replay else 'kapalı'}): "
                  f"Türkiye %{ft['once']['turkiye'] * 100:.1f} -> %{ft['sonra']['turkiye'] * 100:.1f}, "
                  f"GTSRB %{ft['once']['gtsrb'] * 100:.2f} -> %{ft['sonra']['gtsrb'] * 100:.2f}")
    (out / "sonuclar.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
