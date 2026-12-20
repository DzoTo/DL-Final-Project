"""
Prepare the TRAINING data (Fruits-360) for my 10 fruit classes.

What this script does, in order:
  1. Download only my classes from the Fruits-360 GitHub repo (100x100 version).
  2. List every downloaded image together with my class name.
  3. Split into train / val by Fruits-360 folder, so the same fruit is never in both.
  4. Keep the same number of images per class (balance).
  5. Leakage check with image fingerprints:
     a. remove val images that are near-copies of a train image,
     b. check that none of my 339 phone photos is a near-copy of a train/val image.
  6. Save data/splits/train.csv, data/splits/val.csv and data/leakage_check.csv.
  7. Real web photos (Experiment 3): take the photos marked keep=1 in data/web_review.csv,
     copy them into data/web/realworld/<class>/, split per class into web-train / web-val,
     check them against the phone photos, save data/splits/web_train.csv and web_val.csv.

Run it from the project folder:
    python scripts/prepare_data.py

The images go to data/web/ (gitignored). Only the small CSV files are committed.
"""

import csv
import os
import random
import subprocess

import kagglehub
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps

from common import IMAGE_SIZE


# ----------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------

REPO_URL = "https://github.com/fruits-360/fruits-360-100x100"
PINNED_COMMIT = "4a3e02797b3c954df5e694d521017fb6d0191152"  # exact version I used (2026-12-14)
DOWNLOAD_DIR = "data/web/fruits360"

SPLITS_DIR = "data/splits"
LEAKAGE_FILE = "data/leakage_check.csv"
PHONE_METADATA = "data/test_phone/metadata.csv"
PHONE_DIR = "data/test_phone"

SEED = 42                # fixed seed, so the split is the same every time
TRAIN_PER_CLASS = 500    # at most this many train images per class
VAL_PER_CLASS = 150      # at most this many val images per class (after removing copies)
VAL_POOL_PER_CLASS = 400 # val candidates per class before removing copies (extra, so 150 remain)
VAL_FOLDER_SHARE = 0.2   # for classes with 3+ folders: about 20% of the folders go to val
# Folders with a look that no other folder of the class has. They always stay in train,
# otherwise the model never sees that look (found in the first test run: grape val F1 was 0).
KEEP_IN_TRAIN = ["Grape Blue 1", "Grape Pink 1"]
HASH_SIZE = 16           # fingerprint grid: 16 x 16 = 256 bits (8 x 8 was too coarse for Fruits-360)
DUPLICATE_DISTANCE = 10  # two images with fingerprint distance <= 10 (of 256 bits) count as near-copies

# Real web photos (Experiment 3)
WEB_REVIEW = "data/web_review.csv"   # my cleaning list: one row per web photo, keep = 1 or 0
KAGGLE_DATASET = "dilshadesbergenov/10-fruits-real-world-dataset/versions/1"   # pinned version
MANUAL_DIR = "data/web/manual"       # photos I collected by hand (tangerine)
WEB_DIR = "data/web/realworld"       # kept photos are copied here, one folder per class
WEB_VAL_SHARE = 0.3                  # per class: 30% of the kept web photos go to web-val

# Fruits-360 folder name  ->  my class name.
# Not used on purpose: "Orange peeled 1" (peeled, looks different), grapefruit, tangelo,
# cherry tomato, orange pepper (not my classes, only look similar).
CLASS_MAP = {
    # apple (30 folders)
    "Apple 5": "apple", "Apple 6": "apple", "Apple 7": "apple", "Apple 8": "apple",
    "Apple 9": "apple", "Apple 10": "apple", "Apple 11": "apple", "Apple 12": "apple",
    "Apple 13": "apple", "Apple 14": "apple", "Apple 17": "apple", "Apple 18": "apple",
    "Apple 19": "apple", "Apple 20": "apple", "Apple 21": "apple", "Apple 22": "apple",
    "Apple 23": "apple", "Apple Braeburn 1": "apple", "Apple Crimson Snow 1": "apple",
    "Apple Golden 1": "apple", "Apple Golden 2": "apple", "Apple Golden 3": "apple",
    "Apple Granny Smith 1": "apple", "Apple Pink Lady 1": "apple", "Apple Red 1": "apple",
    "Apple Red 2": "apple", "Apple Red 3": "apple", "Apple Red Delicious 1": "apple",
    "Apple Red Yellow 1": "apple", "Apple Red Yellow 2": "apple",
    # banana (6 folders)
    "Banana 1": "banana", "Banana 2": "banana", "Banana 3": "banana", "Banana 4": "banana",
    "Banana Lady Finger 1": "banana", "Banana Red 1": "banana",
    # grape (9 folders)
    "Grape 1": "grape", "Grape Blue 1": "grape", "Grape Pink 1": "grape", "Grape pink 2": "grape",
    "grape pink 3": "grape", "Grape White 1": "grape", "Grape White 2": "grape",
    "Grape White 3": "grape", "Grape White 4": "grape",
    # kiwi (3 folders)
    "Kiwi 1": "kiwi", "Kiwi 2": "kiwi", "Kiwi 3": "kiwi",
    # lemon (2 folders)
    "Lemon 1": "lemon", "Lemon Meyer 1": "lemon",
    # orange (5 folders)
    "Orange 1": "orange", "Orange 2": "orange", "Orange 3": "orange", "orange 4": "orange",
    "Orange 5": "orange",
    # pear (20 folders)
    "Pear 1": "pear", "Pear 2": "pear", "Pear 3": "pear", "Pear 5": "pear", "Pear 6": "pear",
    "Pear 7": "pear", "Pear 8": "pear", "Pear 9": "pear", "Pear 10": "pear", "Pear 11": "pear",
    "Pear 12": "pear", "Pear 13": "pear", "Pear 14": "pear", "Pear Abate 1": "pear",
    "Pear Forelle 1": "pear", "Pear Kaiser 1": "pear", "Pear Monster 1": "pear",
    "Pear Red 1": "pear", "Pear Stone 1": "pear", "Pear Williams 1": "pear",
    # persimmon (1 folder, called "Kaki" in Fruits-360)
    "Kaki 1": "persimmon",
    # pomegranate (1 folder)
    "Pomegranate 1": "pomegranate",
    # tangerine (2 folders)
    "Mandarine 1": "tangerine", "Clementine 1": "tangerine",
}


# ----------------------------------------------------------------------------------------------
# Step 1: download only my folders
# ----------------------------------------------------------------------------------------------

def download_fruits360():
    # 1a. Clone without images: only the list of files (small, fast).
    #     If an earlier run already did this, reuse it (safe to run the script again).
    if not os.path.exists(DOWNLOAD_DIR):
        print("Step 1a: cloning the file list (no images yet) ...")
        subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", REPO_URL, DOWNLOAD_DIR],
                       check=True)
    else:
        print("Step 1a: clone already exists, reusing it:", DOWNLOAD_DIR)

    # 1b. Go to the exact version I used, so everyone gets the same images.
    subprocess.run(["git", "checkout", "--quiet", PINNED_COMMIT], cwd=DOWNLOAD_DIR, check=True)

    # 1c. Download the images, one class at a time, so I can see the progress.
    #     "sparse-checkout add" = "also give me these folders". Folders already there are skipped.
    print("Step 1c: downloading images class by class (can take a few minutes) ...")
    for my_class in sorted(set(CLASS_MAP.values())):
        wanted = []
        for folder, folder_class in CLASS_MAP.items():
            if folder_class == my_class:
                wanted.append("Training/" + folder)   # both parts of each folder
                wanted.append("Test/" + folder)
        subprocess.run(["git", "sparse-checkout", "add"] + wanted, cwd=DOWNLOAD_DIR, check=True)
        print("   downloaded:", my_class, "(" + str(len(wanted) // 2) + " folders)")
    print("Step 1: done")


# ----------------------------------------------------------------------------------------------
# Step 2: list all images
# ----------------------------------------------------------------------------------------------

def list_images():
    # One row per image: path, my class, Fruits-360 folder, and which part (Training or Test).
    rows = []
    for folder, my_class in CLASS_MAP.items():
        for part in ["Training", "Test"]:
            folder_path = DOWNLOAD_DIR + "/" + part + "/" + folder
            for file_name in sorted(os.listdir(folder_path)):
                if file_name.lower().endswith(".jpg"):
                    rows.append({
                        "path": folder_path + "/" + file_name,
                        "label": my_class,
                        "source_folder": folder,
                        "source_part": part,
                    })
    print("Step 2: found", len(rows), "images in", len(CLASS_MAP), "folders")
    return rows


# ----------------------------------------------------------------------------------------------
# Step 3 + 4: split by folder, then balance
# ----------------------------------------------------------------------------------------------

def split_and_balance(rows, rng):
    # Which folders belong to which class?
    folders_of_class = {}
    for folder, my_class in CLASS_MAP.items():
        if my_class not in folders_of_class:
            folders_of_class[my_class] = []
        folders_of_class[my_class].append(folder)

    # Decide the split rule per class.
    val_folders = set()          # folders that go completely to val
    split_by_part = set()        # classes where Training -> train and Test -> val
    for my_class, folders in folders_of_class.items():
        if len(folders) >= 3:
            # Enough folders: hold out whole folders (= fruits the model never saw in training).
            n_val = max(1, round(len(folders) * VAL_FOLDER_SHARE))
            # Only folders that are allowed to go to val can be chosen.
            allowed = []
            for folder in sorted(folders):
                if folder not in KEEP_IN_TRAIN:
                    allowed.append(folder)
            chosen = rng.sample(allowed, n_val)
            for folder in chosen:
                val_folders.add(folder)
        else:
            # Only 1-2 folders: use the Fruits-360 Training part for train and its Test part for val.
            # Same fruit in both, so in Step 5 I remove val images that are near-copies of a train image.
            split_by_part.add(my_class)

    # Put every image into train or val.
    train_rows = []
    val_rows = []
    for row in rows:
        if row["label"] in split_by_part:
            if row["source_part"] == "Training":
                train_rows.append(row)
            else:
                val_rows.append(row)
        else:
            if row["source_folder"] in val_folders:
                val_rows.append(row)
            else:
                train_rows.append(row)

    # Balance: keep at most N images per class, chosen at random (with the fixed seed).
    # For val I keep a bigger pool here; Step 5 removes near-copies and then cuts it to 150.
    train_rows = keep_at_most(train_rows, TRAIN_PER_CLASS, rng)
    val_rows = keep_at_most(val_rows, VAL_POOL_PER_CLASS, rng)

    print("Step 3: val folders (whole fruits held out):", sorted(val_folders))
    print("Step 3: classes split by Fruits-360 Training/Test part:", sorted(split_by_part))
    return train_rows, val_rows


def keep_at_most(rows, max_per_class, rng):
    # Group rows by class.
    by_class = {}
    for row in rows:
        if row["label"] not in by_class:
            by_class[row["label"]] = []
        by_class[row["label"]].append(row)

    # Take a random sample of each class (or all of it, if the class is small).
    result = []
    for my_class in sorted(by_class):
        class_rows = by_class[my_class]
        if len(class_rows) > max_per_class:
            class_rows = rng.sample(class_rows, max_per_class)
        result.extend(class_rows)
    return result


# ----------------------------------------------------------------------------------------------
# Step 5: leakage check with a simple image fingerprint (difference hash, "dHash")
# ----------------------------------------------------------------------------------------------

def image_hash(path):
    # 1. Make the image small and grey: 17 x 16 pixels. Colour and small details no longer matter.
    width = HASH_SIZE + 1
    image = Image.open(path).convert("L").resize((width, HASH_SIZE))
    pixels = list(image.getdata())

    # 2. For each row, compare each pixel with its right neighbour: brighter -> 1, else 0.
    #    That gives 16 x 16 = 256 bits, stored as one big integer.
    bits = 0
    for y in range(HASH_SIZE):
        for x in range(HASH_SIZE):
            left = pixels[y * width + x]
            right = pixels[y * width + x + 1]
            bits = bits * 2
            if left > right:
                bits = bits + 1
    return bits


def hash_distance(hash_a, hash_b):
    # Number of the 256 bits that differ. 0 = same picture, ~128 = unrelated pictures.
    return bin(hash_a ^ hash_b).count("1")


def find_nearest(query_hash, candidates):
    # candidates = list of (path, hash). Return the closest one and its distance.
    best_path = ""
    best_distance = 999
    for path, candidate_hash in candidates:
        distance = hash_distance(query_hash, candidate_hash)
        if distance < best_distance:
            best_distance = distance
            best_path = path
    return best_path, best_distance


def leakage_check(train_rows, val_pool, rng):
    print("Step 5: computing image fingerprints (takes a few minutes) ...")
    train_hashes = [(row["path"], image_hash(row["path"])) for row in train_rows]

    results = []   # one row per checked image, saved to data/leakage_check.csv

    # Check A: is a val candidate a near-copy of a train image? If yes, remove it from val.
    val_kept = []
    for row in val_pool:
        nearest_path, distance = find_nearest(image_hash(row["path"]), train_hashes)
        is_copy = distance <= DUPLICATE_DISTANCE
        results.append({"check": "val_vs_train", "image": row["path"], "nearest": nearest_path,
                        "distance": distance, "duplicate": int(is_copy)})
        if not is_copy:
            val_kept.append(row)
    removed = len(val_pool) - len(val_kept)
    print("Step 5a: removed", removed, "of", len(val_pool), "val candidates (near-copies of train)")

    # Now cut val to at most 150 per class.
    val_rows = keep_at_most(val_kept, VAL_PER_CLASS, rng)

    # Check B: is any of my phone photos a near-copy of a train or val image? Expected: no.
    val_hashes = [(row["path"], image_hash(row["path"])) for row in val_rows]
    phone_rows = list(csv.DictReader(open(PHONE_METADATA, encoding="utf-8")))
    phone_copies = 0
    for row in phone_rows:
        phone_path = PHONE_DIR + "/" + row["path"]
        nearest_path, distance = find_nearest(image_hash(phone_path), train_hashes + val_hashes)
        is_copy = distance <= DUPLICATE_DISTANCE
        if is_copy:
            phone_copies = phone_copies + 1
        results.append({"check": "phone_vs_trainval", "image": phone_path, "nearest": nearest_path,
                        "distance": distance, "duplicate": int(is_copy)})
    print("Step 5b: phone photos that are near-copies of a train/val image:", phone_copies,
          "of", len(phone_rows))

    return val_rows, results


# ----------------------------------------------------------------------------------------------
# Step 6: save the CSV files
# ----------------------------------------------------------------------------------------------

def save_csv(path, rows, columns):
    folder = os.path.dirname(path)
    if folder != "":
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print("Step 6: saved", path, "(" + str(len(rows)) + " rows)")


def print_counts(name, rows):
    counts = {}
    for row in rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    print(name, "per class:", dict(sorted(counts.items())), "total:", len(rows))


# ----------------------------------------------------------------------------------------------
# Step 7: real web photos (Experiment 3)
# ----------------------------------------------------------------------------------------------

def shrink_and_save(source_path, new_path):
    # The same steps as load_image() in common.py (without the tensor part):
    image = Image.open(source_path)
    image = ImageOps.exif_transpose(image)        # apply the "rotate me" EXIF tag
    image = image.convert("RGB")                  # always 3 colour channels
    image = TF.resize(image, IMAGE_SIZE)          # short side -> 100
    image = TF.center_crop(image, IMAGE_SIZE)     # centre 100 x 100
    image.save(new_path)                          # PNG = lossless, the pixels stay exactly the same


def prepare_web_photos():
    # 7a. Get the Kaggle dataset (downloaded once, then taken from the kagglehub cache).
    kaggle_folder = kagglehub.dataset_download(KAGGLE_DATASET)
    kaggle_folder = os.path.join(kaggle_folder, "uz_dataset", "train")
    print("Step 7: Kaggle photos are in", kaggle_folder)

    # 7b. Read my cleaning list and keep only the rows with keep = 1.
    with open(WEB_REVIEW, encoding="utf-8") as f:
        review_rows = list(csv.DictReader(f))
    kept_rows = []
    for row in review_rows:
        if row["keep"] == "1":
            kept_rows.append(row)
    print("Step 7: kept web photos:", len(kept_rows), "of", len(review_rows))

    # 7c. Shrink every kept photo ONCE and save it to data/web/realworld/<class>/.
    #     Same steps as load_image() in common.py, so the model gets exactly the same pixels,
    #     but training no longer has to open and shrink a big photo again in every epoch.
    web_rows = []
    for row in kept_rows:
        if row["source"] == "kaggle_realworld":
            source_path = os.path.join(kaggle_folder, row["file"])
        else:
            source_path = os.path.join(MANUAL_DIR, row["file"])
        # New name: source folder + file name, e.g. "0_olma/000001.jpg" -> "0_olma_000001.png"
        new_name = os.path.splitext(row["file"].replace("/", "_"))[0] + ".png"
        new_path = WEB_DIR + "/" + row["label"] + "/" + new_name
        os.makedirs(os.path.dirname(new_path), exist_ok=True)
        if not os.path.exists(new_path):
            shrink_and_save(source_path, new_path)
        web_rows.append({"path": new_path, "label": row["label"],
                         "source_folder": row["source"], "source_part": "web"})

    # 7d. Split per class: shuffle (fixed seed), first 30% -> web-val, the rest -> web-train.
    #     A separate random generator, so the Fruits-360 split above does not change.
    web_rng = random.Random(SEED)
    web_train = []
    web_val = []
    for my_class in sorted(set(CLASS_MAP.values())):
        class_rows = []
        for row in web_rows:
            if row["label"] == my_class:
                class_rows.append(row)
        web_rng.shuffle(class_rows)
        n_val = round(len(class_rows) * WEB_VAL_SHARE)
        web_val.extend(class_rows[:n_val])
        web_train.extend(class_rows[n_val:])

    # 7e. Leakage check: is any phone photo a near-copy of a web photo? Expected: no.
    web_hashes = [(row["path"], image_hash(row["path"])) for row in web_rows]
    with open(PHONE_METADATA, encoding="utf-8") as f:
        phone_rows = list(csv.DictReader(f))
    results = []
    phone_copies = 0
    for row in phone_rows:
        phone_path = PHONE_DIR + "/" + row["path"]
        nearest_path, distance = find_nearest(image_hash(phone_path), web_hashes)
        is_copy = distance <= DUPLICATE_DISTANCE
        if is_copy:
            phone_copies = phone_copies + 1
        results.append({"check": "phone_vs_web", "image": phone_path, "nearest": nearest_path,
                        "distance": distance, "duplicate": int(is_copy)})
    print("Step 7: phone photos that are near-copies of a web photo:", phone_copies,
          "of", len(phone_rows))

    return web_train, web_val, results


# ----------------------------------------------------------------------------------------------
# Run all steps
# ----------------------------------------------------------------------------------------------

if __name__ == "__main__":
    rng = random.Random(SEED)   # one random generator with a fixed seed -> same result every run

    download_fruits360()
    all_rows = list_images()
    train, val_pool = split_and_balance(all_rows, rng)
    val, leakage_rows = leakage_check(train, val_pool, rng)
    print_counts("train", train)
    print_counts("val", val)

    split_columns = ["path", "label", "source_folder", "source_part"]
    save_csv(SPLITS_DIR + "/train.csv", train, split_columns)
    save_csv(SPLITS_DIR + "/val.csv", val, split_columns)

    web_train, web_val, web_leakage_rows = prepare_web_photos()
    print_counts("web-train", web_train)
    print_counts("web-val", web_val)
    save_csv(SPLITS_DIR + "/web_train.csv", web_train, split_columns)
    save_csv(SPLITS_DIR + "/web_val.csv", web_val, split_columns)

    save_csv(LEAKAGE_FILE, leakage_rows + web_leakage_rows,
             ["check", "image", "nearest", "distance", "duplicate"])
