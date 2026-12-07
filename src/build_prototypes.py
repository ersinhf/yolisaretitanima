"""Açık küme tanıma için sınıf prototipleri ve benzerlik eşikleri.

Sınıflandırıcı, daha önce hiç görmediği bir nesneyi de (ör. yuvarlak bir belediye logosu)
bildiği sınıflardan birine benzetmek zorunda ve bunu yüksek güvenle yapabiliyor. Ama o nesnenin
öznitelik vektörü ("parmak izi"), o sınıfın gerçek örneklerinin parmak izine pek benzemez.

Bu betik:
  1. Eğitim verisinden her sınıfın ortalama (L2 normlu) öznitelik vektörünü hesaplar -> prototip
  2. Doğrulama verisinde, doğru tanınan gerçek levhaların benzerlik dağılımından eşik seçer:
       sinif_esik[c] : c sınıfının doğru örneklerinin %99'u bu değerin üstünde
       genel_esik    : herhangi bir levha prototipine en yüksek benzerliğin %99'luk alt sınırı
Kullanım:  python src/build_prototypes.py resnet18_ret_tr
Çıktı:     models/<model>_prototip.npz
"""
import sys
from pathlib import Path

import numpy as np
import torch

from classes import REJECT_CLASS
from models import INPUT_SIZE, load_classifier
from preprocess import load_cache
from train_classifier import DEV, normalize, to_tensor

ROOT = Path(__file__).resolve().parent.parent
QUANTILE = 0.01          # gerçek levhaların %1'ini riske at


def last_linear(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]


@torch.no_grad()
def features_and_preds(model, X, bs=512):
    feats, preds = [], []
    store = {}
    h = last_linear(model).register_forward_hook(lambda m, i, o: store.__setitem__("f", i[0]))
    for i in range(0, len(X), bs):
        xb = normalize(to_tensor(torch.from_numpy(X[i:i + bs]).to(DEV)))
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
            logits = model(xb)
        f = torch.nn.functional.normalize(store["f"].float(), dim=1)
        feats.append(f.cpu().numpy())
        preds.append(logits.argmax(1).cpu().numpy())
    h.remove()
    return np.concatenate(feats), np.concatenate(preds)


def load_data(name, split):
    size = INPUT_SIZE[name.split("_")[0]]
    clahe = "clahe" in name
    sfx = f"{size}{'_clahe' if clahe else ''}"
    X, y = load_cache(size, clahe)[split]
    parts_X, parts_y = [X], [y]
    key = "train" if split == "train" else "val"
    if "_ret" in name:
        rj = np.load(ROOT / "data" / "cache" / f"reject{'_tr' if '_tr' in name else ''}_{sfx}.npz")
        parts_X.append(rj[f"X_{key}"]); parts_y.append(rj[f"y_{key}"])
    if "_tr" in name:
        # MTSD/DFG eklenmiş modeller tr_dis önbelleğini kullanır; ad bunu söylemiyorsa 2. argümanla verilir
        tag = sys.argv[2] if len(sys.argv) > 2 else "tr_dis" if any(s in name for s in ("_dfg", "_dis")) else "tr"
        tr = np.load(ROOT / "data" / "cache" / f"{tag}_{sfx}.npz")
        parts_X.append(tr[f"X_{key}"]); parts_y.append(tr[f"y_{key}"])
    return np.concatenate(parts_X), np.concatenate(parts_y)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "resnet18_ret_tr"
    model = load_classifier(name, ROOT / "models", DEV)
    C = last_linear(model).out_features
    Xtr, ytr = load_data(name, "train")
    Ftr, _ = features_and_preds(model, Xtr)
    protos = np.zeros((C, Ftr.shape[1]), np.float32)
    has = np.zeros(C, bool)
    for c in np.unique(ytr):
        m = Ftr[ytr == c].mean(0)
        protos[c] = m / (np.linalg.norm(m) + 1e-9)
        has[c] = True
    sign_cls = np.array([c for c in range(C) if has[c] and c != REJECT_CLASS])

    Xva, yva = load_data(name, "val")
    Fva, pva = features_and_preds(model, Xva)
    ok = (pva == yva) & (yva != REJECT_CLASS)
    sims = Fva @ protos.T                                    # (N, C) kosinüs benzerliği
    own = sims[np.arange(len(yva)), yva]
    smax = sims[:, sign_cls].max(1)
    genel = float(np.quantile(smax[ok], QUANTILE))
    sinif = np.full(C, float(np.quantile(own[ok], QUANTILE)), np.float32)   # az örnekli sınıflar için genel
    for c in np.unique(yva[ok]):
        v = own[ok & (yva == c)]
        if len(v) >= 20:
            sinif[c] = float(np.quantile(v, QUANTILE))
    # Ne kadar etkili? "Levha değil" doğrulama örneklerinden kaçı bir levha sınıfına benzetilmişti
    # ve benzerlik kontrolü bunlardan kaçını yakalıyor?
    neg = yva == REJECT_CLASS
    leaked = neg & (pva != REJECT_CLASS)
    caught = leaked & ((smax < genel) | (sims[np.arange(len(pva)), np.minimum(pva, C - 1)] < sinif[pva]))
    np.savez(ROOT / "models" / f"{name}_prototip.npz", protos=protos, has=has, sinif_esik=sinif,
             genel_esik=np.float32(genel), quantile=np.float32(QUANTILE))
    print(f"{name}: {has.sum()} sınıf prototipi · genel eşik {genel:.3f} · sınıf eşikleri "
          f"{np.median(sinif[has]):.3f} (medyan)")
    print(f"Doğrulama: doğru tanınan gerçek levhaların %{100 * ((own[ok] >= sinif[yva[ok]]) & (smax[ok] >= genel)).mean():.1f}'i "
          f"kontrolden geçiyor · levha sanılan {leaked.sum()} 'levha değil' örneğinin {caught.sum()}'i yakalanıyor")


if __name__ == "__main__":
    main()
