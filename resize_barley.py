import pathlib
from PIL import Image

SRC = pathlib.Path("Malting_Barley_Dataset/Experiment")
DST = pathlib.Path("Malting_Barley_Dataset/Experiment_small")
MAX = 512
n = 0
for cls_dir in sorted(SRC.iterdir()):
    if not cls_dir.is_dir():
        continue
    out = DST / cls_dir.name
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(cls_dir.iterdir()):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        try:
            im = Image.open(f).convert("RGB")
        except Exception:
            continue
        im.thumbnail((MAX, MAX))
        im.save(out / (f.stem + ".jpg"), format="JPEG", quality=90)
        n += 1
        if n % 300 == 0:
            print("resized", n)
print("DONE total", n)
