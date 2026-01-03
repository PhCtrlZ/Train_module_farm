import shutil
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT
OUT_DIR = DATA_DIR / "combined"

DATASETS = [
    "Human.v1i.yolov8",
    "pipe.v1i.yolov8",
    "plant detection.v1i.yolov8",
    "water.v1i.yolov8",
    "Tools.v1i.yolov8",  # bỏ nếu train detect
]

SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}

def find_images_labels(split_dir: Path):
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    if img_dir.exists() and lbl_dir.exists():
        return img_dir, lbl_dir
    return split_dir, split_dir

def load_names(dataset_dir: Path):
    y = dataset_dir / "data.yaml"
    data = yaml.safe_load(y.read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names.keys())]
    return names

def ensure_out_dirs():
    for s in ["train", "val", "test"]:
        (OUT_DIR / "images" / s).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / s).mkdir(parents=True, exist_ok=True)

def merge():
    ensure_out_dirs()

    global_names = []
    ds_map = {}

    # tạo global class list
    for ds in DATASETS:
        ds_dir = DATA_DIR / ds
        y = ds_dir / "data.yaml"
        if not y.exists():
            print(f"Skipping dataset {ds}: {y} not found")
            continue
        names = load_names(ds_dir)
        mapping = {}
        for lid, cname in enumerate(names):
            if cname not in global_names:
                global_names.append(cname)
            mapping[lid] = global_names.index(cname)
        ds_map[ds] = mapping

    print("GLOBAL CLASSES:", global_names)

    # copy ảnh + remap label
    for ds in DATASETS:
        ds_dir = DATA_DIR / ds
        mapping = ds_map.get(ds)
        if mapping is None:
            # dataset had no data.yaml or no classes, skip
            continue
        prefix = ds.replace(" ", "_")

        for split_old, split_new in SPLIT_MAP.items():
            split_dir = ds_dir / split_old
            if not split_dir.exists():
                continue

            img_in, lbl_in = find_images_labels(split_dir)
            img_out = OUT_DIR / "images" / split_new
            lbl_out = OUT_DIR / "labels" / split_new

            # copy images (đổi tên để không đè)
            for p in img_in.glob("*.*"):
                if p.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                    continue
                new_name = f"{prefix}__{p.name}"
                shutil.copy2(p, img_out / new_name)

            # remap labels
            for p in lbl_in.glob("*.txt"):
                new_lbl = f"{prefix}__{p.name}"
                outp = lbl_out / new_lbl

                txt = p.read_text(encoding="utf-8").strip().splitlines()
                out_lines = []
                for line in txt:
                    if not line.strip():
                        continue
                    parts = line.split()
                    cls = int(float(parts[0]))
                    parts[0] = str(mapping[cls])
                    out_lines.append(" ".join(parts))

                outp.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    # data.yaml mới (chuẩn cho Ultralytics)
    combined_yaml = {
        "path": str(OUT_DIR).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": global_names,
    }
    (OUT_DIR / "data.yaml").write_text(
        yaml.safe_dump(combined_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8"
    )

    print("DONE:", OUT_DIR)

if __name__ == "__main__":
    merge()
