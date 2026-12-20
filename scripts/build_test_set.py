"""Build the phone test set from the raw photos + hand labels.

Usage:
    python scripts/build_test_set.py --raw raw-dataset --labels data/labels_manual.csv --out data/test_phone

Input layout (as photographed):
    raw-dataset/home/with_lump/<class>/*.jpg      home, evening, room lamp
    raw-dataset/home/with_flash/<class>/*.jpg     home, evening, phone flash OR torch (EXIF Flash tag decides)
    raw-dataset/daylight/<class>/*.jpg            home, day, windowsill, window light
    raw-dataset/outside/<class>/<place>/*.jpg     outside, day: on_bench / on_snow / on_hand_with_sky_and_buidling
    raw-dataset/shop/<class>/*.jpg                shop, evening, store light

Hand labels (data/labels_manual.csv, keyed by orig_path): setup code, n_fruits, variety,
other_class_visible, notes. background / support / view are derived from the setup code.

Output:
    data/test_phone/images/<class>/<image_id>.jpg   long side 1280 px, orientation applied,
                                                    EXIF reduced to Make/Model/DateTimeOriginal/Flash
    data/test_phone/metadata.csv                    one row per photo
"""
import argparse
import csv
import hashlib
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

CLASS_FIX = {"pomegranat": "pomegranate"}  # folder-name typo
LONG_SIDE = 1280
JPEG_QUALITY = 92
BURST_GAP_S = 20  # same class + setup, taken <= 20 s after the previous photo -> same near-duplicate group

MAKE, MODEL = 271, 272
EXIF_IFD, DATETIME_ORIGINAL, FLASH = 0x8769, 36867, 37385

# setup code (from labels_manual.csv) -> (setup name, light, background, support, view)
SETUPS = {
    "L1": ("lamp_1_topdown", "lamp", "white_cloth", "surface", "top_down"),
    "L2": ("lamp_2_topdown", "lamp", "white_cloth", "surface", "top_down"),
    "L3": ("lamp_3_plate_side", "lamp", "white_cloth", "plate", "side"),
    "L4": ("lamp_4_plate_side", "lamp", "white_cloth", "plate", "side"),
    "L5": ("lamp_5_hand", "lamp", "wall", "hand", "side"),
    "L6": ("lamp_6_hoodie", "lamp", "black_hoodie", "surface", "top_down"),
    "L7": ("lamp_7_hoodie", "lamp", "black_hoodie", "surface", "top_down"),
    "L8": ("lamp_8_plate_chair", "lamp", "wall", "plate", "horizontal"),
    "L9": ("lamp_9_plate_chair", "lamp", "wall", "plate", "horizontal"),
    "Ft": ("flash_table", "flash", "white_cloth", "surface", "top_down"),
    "Fh": ("flash_hand", "flash", "wall", "hand", "side"),
    "Fk": ("flash_hoodie", "flash", "black_hoodie", "surface", "top_down"),
    "Fp": ("torch_plate_chair", "torch", "wall", "plate", "horizontal"),
    "D1": ("daylight_1_plate", "daylight", "windowsill", "plate", "top_down"),
    "D2": ("daylight_2_plate", "daylight", "windowsill", "plate", "top_down"),
    "Ob": ("outside_bench", "daylight", "bench", "surface", "side"),
    "Os": ("outside_snow", "daylight", "snow", "surface", "top_down"),
    "Oh": ("outside_hand", "daylight", "sky_buildings", "hand", "upward"),
    "Sc": ("shop_crate", "shop_light", "shop_crate", "crate", "top_down"),
    "Sb": ("shop_bag", "shop_light", "shop_bag", "bag", "top_down"),
    "Sh": ("shop_hand", "shop_light", "shop", "hand", "side"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def location_from_path(rel: Path) -> str:
    top = rel.parts[0]
    return {"home": "home", "daylight": "home", "outside": "outside", "shop": "shop"}[top]


def class_from_path(rel: Path) -> str:
    top = rel.parts[0]
    cls = rel.parts[2] if top == "home" else rel.parts[1]
    return CLASS_FIX.get(cls, cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw-dataset")
    ap.add_argument("--labels", default="data/labels_manual.csv")
    ap.add_argument("--out", default="data/test_phone")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)

    with open(args.labels, encoding="utf-8") as f:
        manual = {r["orig_path"]: r for r in csv.DictReader(f)}

    records = []
    for p in sorted(raw.rglob("*.jpg")):
        rel = p.relative_to(raw).as_posix()
        if rel not in manual:
            raise SystemExit(f"no hand label for {rel}")
        lab = manual.pop(rel)
        code = lab["setup"]
        setup, light, background, support, view = SETUPS[code]

        im = Image.open(p)
        exif = im.getexif()
        sub = exif.get_ifd(EXIF_IFD)
        if sub.get(DATETIME_ORIGINAL) is None:
            raise SystemExit(f"no EXIF capture time in {rel}")
        taken = datetime.strptime(sub[DATETIME_ORIGINAL], "%Y:%m:%d %H:%M:%S")
        flash_fired = bool(sub.get(FLASH, 0) & 1)

        # consistency checks between hand labels, folders and EXIF
        if code[0] == "F" and (code == "Fp") == flash_fired:
            raise SystemExit(f"{rel}: setup {code} but EXIF flash_fired={flash_fired}")
        if code[0] != "F" and flash_fired:
            raise SystemExit(f"{rel}: flash fired outside the flash folder")

        records.append(dict(
            src=p, rel=rel, cls=class_from_path(Path(rel)), location=location_from_path(Path(rel)),
            setup=setup, light=light, background=background, support=support, view=view,
            time_of_day="day" if 6 <= taken.hour < 17 else "evening",
            flash_fired=int(flash_fired), taken=taken, exif=exif, sub=sub, size=im.size, lab=lab))
    if manual:
        raise SystemExit(f"hand labels without a photo: {sorted(manual)[:5]} ...")

    records.sort(key=lambda r: (r["cls"], r["location"], r["setup"], r["taken"], r["rel"]))

    counters, group_counter, prev = {}, {}, None
    for r in records:
        counters[r["cls"]] = counters.get(r["cls"], 0) + 1
        r["image_id"] = f"{r['cls']}_{counters[r['cls']]:03d}"  # conditions live in metadata.csv
        same_burst = (prev is not None and (prev["cls"], prev["setup"]) == (r["cls"], r["setup"])
                      and 0 <= (r["taken"] - prev["taken"]).total_seconds() <= BURST_GAP_S)
        if same_burst:
            r["group_id"] = prev["group_id"]
        else:
            group_counter[r["cls"]] = group_counter.get(r["cls"], 0) + 1
            r["group_id"] = f"{r['cls']}_g{group_counter[r['cls']]:03d}"
        prev = r

    rows = []
    for r in records:
        dst = out / "images" / r["cls"] / f"{r['image_id']}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        im = ImageOps.exif_transpose(Image.open(r["src"])).convert("RGB")
        im.thumbnail((LONG_SIDE, LONG_SIDE), Image.LANCZOS)
        new_exif = Image.Exif()
        for tag in (MAKE, MODEL):
            if r["exif"].get(tag):
                new_exif[tag] = r["exif"][tag]
        new_exif[EXIF_IFD] = {t: r["sub"][t] for t in (DATETIME_ORIGINAL, FLASH) if t in r["sub"]}
        im.save(dst, "JPEG", quality=JPEG_QUALITY, exif=new_exif.tobytes())

        lab = r["lab"]
        rows.append({
            "image_id": r["image_id"],
            "path": dst.relative_to(out).as_posix(),
            "label": r["cls"],
            "location": r["location"],
            "time_of_day": r["time_of_day"],
            "light": r["light"],
            "setup": r["setup"],
            "background": r["background"],
            "support": r["support"],
            "view": r["view"],
            "n_fruits": lab["n_fruits"],
            "variety": lab["variety"],
            "other_class_visible": lab["other_class_visible"],
            "group_id": r["group_id"],
            "taken_at": r["taken"].isoformat(),
            "flash_fired": r["flash_fired"],
            "device": r["exif"].get(MODEL, ""),
            "notes": lab["notes"],
            "orig_path": r["rel"],
            "orig_sha256": sha256(r["src"]),
            "orig_width": r["size"][0],
            "orig_height": r["size"][1],
        })

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} images to {out}")


if __name__ == "__main__":
    main()
