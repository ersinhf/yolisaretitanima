"""YolIsaretiTanima.exe'yi derler (PyInstaller) ve uygulama simgesini üretir.

Kullanım:  python desktop/build_exe.py
Çıktı:     proje klasöründe YolIsaretiTanima.exe
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def make_icon():
    """Kırmızı çerçeveli üçgen uyarı levhası ve ünlem işareti."""
    S = 256
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    tri = [(S / 2, 14), (S - 10, S - 26), (10, S - 26)]
    d.polygon(tri, fill=(236, 70, 71))
    inner = [(S / 2, 70), (S - 52, S - 50), (52, S - 50)]
    d.polygon(inner, fill=(255, 255, 255))
    d.rounded_rectangle([S / 2 - 11, 105, S / 2 + 11, 172], radius=8, fill=(25, 25, 25))
    d.ellipse([S / 2 - 12, 182, S / 2 + 12, 206], fill=(25, 25, 25))
    out = HERE / "simge.ico"
    img.save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return out


def main():
    ico = make_icon()
    work = Path(tempfile.mkdtemp(prefix="yolisareti_build_"))
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile", "--windowed",
           "--name", "YolIsaretiTanima", "--icon", str(ico),
           "--add-data", f"{ico};.",
           "--distpath", str(ROOT), "--workpath", str(work / "build"), "--specpath", str(work),
           str(HERE / "launcher.py")]
    subprocess.run(cmd, check=True)
    exe = ROOT / "YolIsaretiTanima.exe"
    print(f"\nHazır: {exe}  ({exe.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
