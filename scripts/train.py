"""
Train the models and save everything the analysis needs.

One run = one model + one seed. For each run a folder runs/<experiment>/<model>_seed<seed>/ is made with:
  config.json      all settings of this run
  log.csv          one line per epoch: train loss, val loss, val accuracy, val macro-F1
  model.pt         the weights of the BEST epoch (best val macro-F1)   [not in git: too big]
  preds_val.csv    for every val image:   path, true label, predicted label, the 10 scores
                   (val = the set used to choose the best epoch: Fruits-360 val, or web-val in exp3)
  preds_phone.csv  for every phone photo: the same
  preds_val_fruits360.csv   (exp3 only) Fruits-360 val, for comparison with exp1 and exp2

Run from the project folder:
    python scripts/train.py --experiment exp3_web                             (all 6 runs)
    python scripts/train.py --experiment exp3_web --models scratch --seeds 1  (only one run)

Experiments (see RESULTS_HISTORY.md):
    exp1_baseline   Fruits-360, no augmentation
    exp2_augment    Fruits-360, with augmentation of the training images
    exp3_web        Fruits-360 + real web photos, with augmentation, best epoch chosen on web-val
"""

import argparse
import csv
import json
import os
import random
import time

import torch
import torch.nn as nn

from common import AUGMENT, CLASSES, FruitDataset, make_model, predict, macro_f1


# ----------------------------------------------------------------------------------------------
# Settings (the same for every run, except the learning rate per model)
# ----------------------------------------------------------------------------------------------

EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = {
    "scratch": 0.001,     # random start: bigger steps
    "resnet18": 0.0001,   # pretrained start: small steps, so the ImageNet knowledge is not destroyed
}

TRAIN_CSV = "data/splits/train.csv"
VAL_CSV = "data/splits/val.csv"
WEB_TRAIN_CSV = "data/splits/web_train.csv"
WEB_VAL_CSV = "data/splits/web_val.csv"
PHONE_CSV = "data/test_phone/metadata.csv"
PHONE_FOLDER = "data/test_phone"
RUNS_FOLDER = "runs"

WEB_REPEAT = 5   # exp3: every web-train photo is used 5 times per epoch (each time augmented differently)

# What each experiment changes. Everything else is exactly the same code for all experiments.
#   augment: random changes to the training images (see AUGMENT in common.py)
#   web:     add the real web photos to training, and choose the best epoch on web-val
EXPERIMENTS = {
    "exp1_baseline": {"augment": False, "web": False},
    "exp2_augment":  {"augment": True,  "web": False},
    "exp3_web":      {"augment": True,  "web": True},
}


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------

def set_seed(seed):
    # Fix every source of randomness, so the same seed gives the same run.
    random.seed(seed)
    torch.manual_seed(seed)          # random start weights (CPU and GPU)
    torch.backends.cudnn.deterministic = True   # GPU: always use the same (repeatable) algorithms
    torch.backends.cudnn.benchmark = False


def save_predictions(path, dataset, logits, labels):
    # One row per image: path, true class, predicted class, then the 10 raw scores.
    # The notebook computes every metric from these files (no model needed).
    predicted = logits.argmax(dim=1)          # the class with the highest score
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "predicted"] + ["logit_" + c for c in CLASSES])
        for i in range(len(dataset)):
            scores = [round(x, 5) for x in logits[i].tolist()]
            writer.writerow([dataset.path_of(i), CLASSES[labels[i]], CLASSES[predicted[i]]] + scores)


# ----------------------------------------------------------------------------------------------
# One training run
# ----------------------------------------------------------------------------------------------

def train_one_run(experiment, model_name, seed, device):
    augment = EXPERIMENTS[experiment]["augment"]
    use_web = EXPERIMENTS[experiment]["web"]
    run_folder = RUNS_FOLDER + "/" + experiment + "/" + model_name + "_seed" + str(seed)
    os.makedirs(run_folder, exist_ok=True)
    print("\n=== run:", run_folder, "| augmentation:", augment, "| web photos:", use_web, "===")

    set_seed(seed)

    # --- Data ---
    # Only the training images are augmented. Val and phone images are always used as they are.
    fruits360_train = FruitDataset(TRAIN_CSV, augment=augment)
    fruits360_val = FruitDataset(VAL_CSV)
    phone_data = FruitDataset(PHONE_CSV, PHONE_FOLDER)

    if use_web:
        # Train on Fruits-360 + web-train. The web part is added WEB_REPEAT times (ConcatDataset
        # simply puts the datasets one after another, like one long list).
        web_train = FruitDataset(WEB_TRAIN_CSV, augment=augment)
        train_data = torch.utils.data.ConcatDataset([fruits360_train] + [web_train] * WEB_REPEAT)
        # The best epoch is chosen on real photos (web-val), not on lab photos.
        val_data = FruitDataset(WEB_VAL_CSV)
    else:
        train_data = fruits360_train
        val_data = fruits360_val
    print("train images per epoch:", len(train_data), "| val images:", len(val_data))

    # The train loader shuffles the images every epoch (order depends on the seed).
    # Val and phone are never shuffled: the order must match the CSV for saving predictions.
    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True,
                                               generator=shuffle_generator)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
    phone_loader = torch.utils.data.DataLoader(phone_data, batch_size=BATCH_SIZE, shuffle=False)

    # --- Model, loss, optimizer ---
    model = make_model(model_name).to(device)
    loss_function = nn.CrossEntropyLoss()      # softmax + (-log of the true class probability)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE[model_name])

    # --- Training loop ---
    log_rows = []
    best_f1 = -1.0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()                          # training mode (BatchNorm uses batch statistics)
        loss_sum = 0.0
        image_count = 0

        for images, labels in train_loader:    # one batch of 64 images
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)                    # 1. forward: images -> 10 scores each
            loss = loss_function(logits, labels)      # 2. loss: how wrong are the scores?
            optimizer.zero_grad()                     #    (forget the gradients of the last batch)
            loss.backward()                           # 3. backward: gradient for every weight
            optimizer.step()                          # 4. step: Adam changes every weight a little

            loss_sum += loss.item() * len(labels)
            image_count += len(labels)

        train_loss = loss_sum / image_count

        # After each epoch: how good is the model on val (images it never trained on)?
        val_logits, val_labels = predict(model, val_loader, device)
        val_loss = loss_function(val_logits, val_labels).item()
        val_predicted = val_logits.argmax(dim=1)
        val_accuracy = (val_predicted == val_labels).float().mean().item()
        val_f1 = macro_f1(val_labels.tolist(), val_predicted.tolist())

        print("epoch", epoch, "| train loss", round(train_loss, 4), "| val loss", round(val_loss, 4),
              "| val acc", round(val_accuracy, 4), "| val macro-F1", round(val_f1, 4))
        log_rows.append({"epoch": epoch, "train_loss": round(train_loss, 5),
                         "val_loss": round(val_loss, 5), "val_accuracy": round(val_accuracy, 5),
                         "val_macro_f1": round(val_f1, 5)})

        # Keep the weights of the best epoch so far (chosen on val, never on the phone photos).
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            torch.save(model.state_dict(), run_folder + "/model.pt")

    minutes = round((time.time() - start_time) / 60, 1)
    print("best epoch:", best_epoch, "| val macro-F1:", round(best_f1, 4), "| time:", minutes, "min")

    # --- Save the log ---
    with open(run_folder + "/log.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)

    # --- Load the best weights and save predictions for val and the phone photos ---
    model.load_state_dict(torch.load(run_folder + "/model.pt", map_location=device))
    val_logits, val_labels = predict(model, val_loader, device)
    phone_logits, phone_labels = predict(model, phone_loader, device)
    save_predictions(run_folder + "/preds_val.csv", val_data, val_logits, val_labels)
    save_predictions(run_folder + "/preds_phone.csv", phone_data, phone_logits, phone_labels)
    # Only saved here. The phone results are looked at in the notebook, after ALL runs are done.

    if use_web:
        # Also predict the Fruits-360 val set, to compare with Experiments 1 and 2.
        f360_loader = torch.utils.data.DataLoader(fruits360_val, batch_size=BATCH_SIZE, shuffle=False)
        f360_logits, f360_labels = predict(model, f360_loader, device)
        save_predictions(run_folder + "/preds_val_fruits360.csv", fruits360_val, f360_logits, f360_labels)

    # --- Save the settings ---
    if augment:
        augmentation_text = str(AUGMENT)     # the full list of random changes, as text
    else:
        augmentation_text = "none"
    config = {"experiment": experiment, "model": model_name, "seed": seed, "epochs": EPOCHS,
              "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE[model_name],
              "optimizer": "Adam", "loss": "cross-entropy", "image_size": 100,
              "augmentation": augmentation_text,
              "web_photos": use_web, "web_repeat": WEB_REPEAT if use_web else 0,
              "val_set": WEB_VAL_CSV if use_web else VAL_CSV,
              "best_epoch": best_epoch, "best_val_macro_f1": round(best_f1, 5),
              "train_images": len(train_data), "val_images": len(val_data),
              "phone_images": len(phone_data), "minutes": minutes, "device": str(device),
              "torch_version": torch.__version__}
    with open(run_folder + "/config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


# ----------------------------------------------------------------------------------------------
# Run all requested runs
# ----------------------------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=list(EXPERIMENTS.keys()))
    parser.add_argument("--models", nargs="+", default=["scratch", "resnet18"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    for model_name in args.models:
        for seed in args.seeds:
            train_one_run(args.experiment, model_name, seed, device)
