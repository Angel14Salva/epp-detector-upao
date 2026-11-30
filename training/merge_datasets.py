"""Une Construction-PPE v1 (1,416 imgs, 11 clases) y v2 (1,000 imgs, 12 clases) en un
solo dataset de 11 clases, sin tocar el test original de v1.

Decisiones (ver sección 4 del informe):
- La clase `none` de v1 son torsos SIN chaleco -> se renombra `no_vest` (equivale al `no_vest` de v2).
- `forklift` (solo en v2) no es EPP -> se descarta.
- v2 no tiene test: se apartan 150 imágenes de su train como `test_v2` (semilla fija).
- Las imágenes con alguna clase de AUSENCIA de EPP se repiten en train (sobremuestreo x2).

Uso:
    python training/merge_datasets.py --v1 RUTA/construction-ppe-v1 --v2 RUTA/construction-ppe-v2 --out RUTA/merged
"""
import argparse
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "Person",
         "no_helmet", "no_goggle", "no_gloves", "no_boots", "no_vest"]
ABSENCE = {NAMES.index(c) for c in ["no_helmet", "no_goggle", "no_gloves", "no_boots", "no_vest"]}

V1_NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "none", "Person",
            "no_helmet", "no_goggle", "no_gloves", "no_boots"]
V2_NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "Person",
            "no_helmet", "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest"]
RENAME = {"none": "no_vest"}
DROP = {"forklift"}


def class_map(src_names):
    m = {}
    for i, n in enumerate(src_names):
        n = RENAME.get(n, n)
        m[i] = None if n in DROP else NAMES.index(n)
    return m


def check_names(root, expected):
    names = yaml.safe_load(open(root / "data.yaml"))["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    assert names == expected, f"{root}: clases inesperadas {names}"


def copy_pair(img, lab_dir, dst, split, prefix, cmap, stats):
    name = f"{prefix}_{img.name}"
    (dst / "images" / split).mkdir(parents=True, exist_ok=True)
    (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, dst / "images" / split / name)
    lab = lab_dir / f"{img.stem}.txt"
    rows = []
    if lab.exists():
        for r in open(lab):
            p = r.split()
            if not p:
                continue
            c = cmap[int(p[0])]
            if c is None:
                continue
            rows.append(" ".join([str(c)] + p[1:5]))
            stats[split][NAMES[c]] += 1
    (dst / "labels" / split / f"{Path(name).stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
    return dst / "images" / split / name, {int(r.split()[0]) for r in rows}


def images(root, split):
    return sorted(p for p in (root / "images" / split).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True, type=Path)
    ap.add_argument("--v2", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--v2-test", type=int, default=150)
    ap.add_argument("--oversample", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    check_names(a.v1, V1_NAMES)
    check_names(a.v2, V2_NAMES)
    if a.out.exists():
        shutil.rmtree(a.out)
    m1, m2 = class_map(V1_NAMES), class_map(V2_NAMES)
    stats = {s: Counter() for s in ["train", "val", "test_v1", "test_v2"]}
    train_list = []

    def add_train(img, lab_dir, prefix, cmap):
        path, cls = copy_pair(img, lab_dir, a.out, "train", prefix, cmap, stats)
        reps = a.oversample if cls & ABSENCE else 1
        train_list.extend([str(path.resolve())] * reps)

    # v1: train / val / test (el test original queda intacto como test_v1)
    for img in images(a.v1, "train"):
        add_train(img, a.v1 / "labels" / "train", "v1", m1)
    for img in images(a.v1, "val"):
        copy_pair(img, a.v1 / "labels" / "val", a.out, "val", "v1", m1, stats)
    for img in images(a.v1, "test"):
        copy_pair(img, a.v1 / "labels" / "test", a.out, "test_v1", "v1", m1, stats)

    # v2: se aparta un test propio desde su train
    v2_train = images(a.v2, "train")
    rng = random.Random(a.seed)
    held = set(rng.sample(range(len(v2_train)), a.v2_test))
    for i, img in enumerate(v2_train):
        if i in held:
            copy_pair(img, a.v2 / "labels" / "train", a.out, "test_v2", "v2", m2, stats)
        else:
            add_train(img, a.v2 / "labels" / "train", "v2", m2)
    for img in images(a.v2, "val"):
        copy_pair(img, a.v2 / "labels" / "val", a.out, "val", "v2", m2, stats)

    (a.out / "train.txt").write_text("\n".join(train_list) + "\n")
    base = {"path": str(a.out.resolve()), "names": dict(enumerate(NAMES))}
    yaml.safe_dump({**base, "train": "train.txt", "val": "images/val", "test": "images/test_v1"},
                   open(a.out / "data.yaml", "w"), sort_keys=False)
    yaml.safe_dump({**base, "train": "train.txt", "val": "images/val", "test": "images/test_v2"},
                   open(a.out / "data_test_v2.yaml", "w"), sort_keys=False)

    n_img = {s: len(list((a.out / "images" / s).glob("*"))) for s in stats}
    print("Imágenes:", n_img, "| entradas en train.txt (con sobremuestreo):", len(train_list))
    print(f"{'clase':<11}" + "".join(f"{s:>10}" for s in stats))
    for c in NAMES:
        print(f"{c:<11}" + "".join(f"{stats[s][c]:>10}" for s in stats))


if __name__ == "__main__":
    main()
