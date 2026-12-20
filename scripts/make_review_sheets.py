"""Contact sheets for checking labels by eye: one JPG per class, labels printed under each thumbnail.

Usage: python scripts/make_review_sheets.py --data data/test_phone --out review
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

T, COLS, TEXT_H = 260, 8, 58


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/test_phone")
    ap.add_argument("--out", default="review")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    by_cls = defaultdict(list)
    with open(data / "metadata.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_cls[r["label"]].append(r)

    for cls, rows in by_cls.items():
        n_rows = (len(rows) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * T, n_rows * (T + TEXT_H)), "white")
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(rows):
            im = Image.open(data / r["path"])
            im.thumbnail((T, T))
            x, y = (i % COLS) * T, (i // COLS) * (T + TEXT_H)
            sheet.paste(im, (x, y))
            lines = [
                r["image_id"],
                f"{r['setup']} | {r['n_fruits']}",
                f"{r['background']} / {r['support']} / {r['view']}",
                f"var={r['variety'] or '-'} other={r['other_class_visible']} {r['group_id'][-4:]}",
            ]
            for k, line in enumerate(lines):
                d.text((x + 3, y + T + 2 + 13 * k), line, fill="red" if r["other_class_visible"] == "1" and k == 3 else "black")
        sheet.save(out / f"{cls}.jpg", quality=88)
    print(f"wrote {len(by_cls)} sheets to {out}")


if __name__ == "__main__":
    main()
