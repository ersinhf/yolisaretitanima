"""Sınıflandırma modelleri: sıfırdan CNN ve transfer learning ile ResNet18."""
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from classes import NUM_CLASSES, NUM_CLASSES_EXT, NUM_CLASSES_TR

# Her modelin beklediği giriş boyutu (piksel)
INPUT_SIZE = {"cnn": 48, "resnet18": 112}


def conv_block(c_in, c_out):
    """Conv-BN-ReLU x2 + MaxPool: uzamsal boyutu yarıya indirir."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class TrafficSignCNN(nn.Module):
    """48x48 RGB giriş için basit bir CNN.

    48 -> 24 -> 12 -> 6 (3 blok), ardından global ortalama havuzlama ve
    iki katmanlı sınıflandırıcı. Yaklaşık 0.33 milyon parametre.
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            nn.Dropout2d(0.1),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(num_classes=NUM_CLASSES, pretrained=True):
    """ImageNet ağırlıklı ResNet18; son katman 43 sınıfa göre değiştirilir."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def build_model(name, num_classes=None):
    """name: 'cnn' / 'resnet18' ya da kayıt adı ('resnet18_clahe_ret' gibi).

    Adında '_ret' geçen modeller 45 çıkışlıdır (43 GTSRB + 'Levha değil' + 'Tanınmayan levha').
    """
    base = name.split("_")[0]
    if num_classes is None:
        num_classes = NUM_CLASSES_TR if "_tr" in name else NUM_CLASSES_EXT if "_ret" in name else NUM_CLASSES
    if base == "cnn":
        return TrafficSignCNN(num_classes)
    if base == "resnet18":
        return build_resnet18(num_classes)
    raise ValueError(f"Bilinmeyen model: {name}")


def load_classifier(name, models_dir, device="cpu"):
    """Kayıtlı sınıflandırıcıyı yükler. Çıkış sayısı dosyanın kendisinden okunur; böylece sınıf
    listesi büyüse de (yeni Türk levhaları) eski modeller çalışmaya devam eder."""
    import torch
    from pathlib import Path
    state = torch.load(Path(models_dir) / f"{name}.pt", map_location=device)
    last = [k for k in state if k.endswith(".weight")][-1]          # son doğrusal katman
    m = build_model(name, num_classes=state[last].shape[0])
    m.load_state_dict(state)
    return m.to(device).eval()
