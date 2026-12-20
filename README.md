# Can you trust a fruit classifier outside the lab?

DSSC5113 individual final project, Option A. I train image classifiers for 10 fruit classes
(apple, banana, grape, kiwi, lemon, orange, pear, persimmon, pomegranate, tangerine) on public
training images and test them on 339 photos I took myself with my phone: at home (lamp, flash,
torch, daylight), outside (bench, snow, in my hand) and in a shop. The phone test set is committed
before any training and is never changed afterwards.

## Question

Can a fruit classifier trained on lab/web images be trusted on my own phone photos taken at home,
outside and in a shop? How much does it lose on my photos, and does it know when it is wrong?

## Hypothesis

Written before training. It is not edited after the results are known; the outcome goes in the
Results section.

1. On my phone photos, the fine-tuned pretrained model (ResNet-18) has a higher macro-F1 than the
   from-scratch CNN: the 95% paired-bootstrap CI of the difference is above 0.
2. Both models score clearly lower on my phone photos than on the validation set (domain drop CI
   above 0), and the from-scratch CNN drops more than the fine-tuned model.
3. The hardest conditions are the shop photos and the flash/torch photos.

## Experiment plan

- **Training data (main experiment):** Fruits-360 (lab photos, one fruit on a white background),
  mapped to my 10 classes. Train/validation split by group, so frames of the same fruit are never
  in both. Near-duplicate check (pHash) against my phone photos.
- **Models:** a small CNN trained from scratch (baseline) and an ImageNet-pretrained ResNet-18,
  fine-tuned. Same data, image size, augmentation and epoch budget for both; 3 seeds each.
- **Test:** the phone test set (`data/test_phone/`), used once at the end, never for tuning.
- **Metrics:** macro-F1; paired bootstrap 95% CI for fine-tuned minus scratch on the phone set;
  domain drop (validation macro-F1 minus phone macro-F1) with a 95% CI from independent bootstrap
  resampling of both sets; results per condition (location, light, background).
- **Calibration:** ECE and reliability diagram; temperature scaling fitted on validation only.
- **Selective prediction:** coverage vs. accuracy; the confidence threshold is chosen on validation.
- **Error analysis:** a gallery of at least 12 phone-set errors, grouped by cause; one negative result.
- **Extra experiment (only if time):** the same two models trained on Fruits-360 plus natural web
  photos. Reported whatever the result; the main results above stay the Fruits-360 ones.

## Results

Phone test set: 339 photos. Mean ± std over 3 seeds. All numbers are computed in `analysis.ipynb` from the
saved predictions (`runs/*/*/preds_*.csv`); CIs are 95% bootstrap intervals with 10,000 resamples.

| Experiment | Training data | Model | Val macro-F1 | Phone macro-F1 | Phone accuracy |
|---|---|---|---|---|---|
| 1 (main plan) | Fruits-360 | small CNN | 0.885 ± 0.035 | 0.074 ± 0.030 | 0.118 |
| 1 (main plan) | Fruits-360 | ResNet-18 | 0.973 ± 0.012 | 0.047 ± 0.007 | 0.140 |
| 2 | Fruits-360 + augmentation | small CNN | 0.736 ± 0.069 | 0.119 ± 0.047 | 0.149 |
| 2 | Fruits-360 + augmentation | ResNet-18 | 0.938 ± 0.017 | 0.158 ± 0.008 | 0.235 |
| 3 (extra) | + real web photos, aug. | small CNN | 0.473 ± 0.023 | 0.222 ± 0.023 | 0.259 |
| 3 (extra) | + real web photos, aug. | ResNet-18 | 0.817 ± 0.009 | **0.525 ± 0.051** | **0.549** |

Val = the validation set used to choose the best epoch: Fruits-360 val in Experiments 1–2, web-val (real web
photos) in Experiment 3.

**Main comparison** (ResNet-18 − small CNN, phone macro-F1, paired bootstrap):

| Experiment | Difference | 95% CI |
|---|---|---|
| 1 | −0.027 | [−0.044, −0.010] |
| 2 | +0.039 | [+0.009, +0.070] |
| 3 | +0.303 | [+0.249, +0.355] |

**Domain drop** (val − phone macro-F1; val and phone resampled independently): ResNet-18 0.926 [0.914, 0.938]
in Experiment 1 and 0.291 [0.227, 0.351] in Experiment 3; small CNN 0.811 [0.791, 0.831] and 0.251 [0.185, 0.312].

**Calibration and selective prediction** (analysis model: Experiment 3 ResNet-18 seed 2, chosen by the best
web-val macro-F1): temperature T = 1.77 fitted on web-val. ECE (15 bins) on web-val 0.122 → 0.066, on phone
0.284 → 0.128. Threshold 0.63 (lowest threshold with ≥ 90% accuracy on answered web-val photos): web-val 76.8%
answered at 90.1% accuracy; phone 51.0% answered at 60.7% accuracy.

**Hypothesis outcome**
1. *Pretrained better on phone photos:* **not supported** in the planned main experiment (Experiment 1, CI
   below 0); **supported** in Experiment 3, CI [+0.249, +0.355].
2. *Both models drop clearly:* **supported** (all drop CIs far above 0). *The scratch CNN drops more:*
   **not supported** (the ResNet-18 drop is larger in both experiments).
3. *Shop and flash/torch hardest:* **not supported.** Accuracy: shop 0.53, home 0.53, outside 0.43; flash 0.51;
   torch 0.33 but only 12 photos. The hardest single condition is the outside bench (0.20).

**Where it breaks** (failure gallery, `results/figures/failure_gallery.png`): background shortcuts (19 of 25
bench photos predicted "banana"), look-alike classes (pear → apple; orange / tangerine / persimmon), crowded
shop scenes and packaging, small fruit or unusual views.

**Negative results:** (1) training on Fruits-360 alone fails on real photos, with or without pretraining;
(2) augmentation alone does not close the gap; (3) temperature and threshold chosen on validation do not
transfer to my photos (60.7% instead of 90% accuracy at the chosen threshold).

Details: [`RESULTS_HISTORY.md`](RESULTS_HISTORY.md) (results of every experiment, written in order),
[`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) (problems, fixes and decisions, with rejected alternatives).

## Deviations from the plan

- **Experiments 2 and 3 were added** after Experiment 1 failed on the phone photos. Each was planned in
  `RESULTS_HISTORY.md` before its training. No setting was chosen by looking at phone results.
- **Calibration, selective prediction and the failure gallery use the Experiment 3 model.** The plan did not
  say which experiment; the Experiment 1 models are close to random on phone photos (macro-F1 0.05), so
  calibrating them would not be informative. The main comparison and domain drop are reported for all
  experiments.
- **Near-duplicate check:** dHash (16 × 16 = 256 bits, near-copy = distance ≤ 10) instead of pHash.
- **Hypothesis 3 and the results per condition** use accuracy per group (groups are small, F1 would be noisy).

## Training data

| Source | Used for | License / origin | Images used |
|---|---|---|---|
| [Fruits-360](https://github.com/fruits-360/fruits-360-100x100) (100×100), © Mihai Oltean, commit `4a3e027` | train + val, all experiments | CC BY-SA 4.0 | train 4,982, val 1,479 |
| [10 Fruits Real-World Dataset](https://www.kaggle.com/datasets/dilshadesbergenov/10-fruits-real-world-dataset), version 1 | web-train / web-val, Experiment 3 | Labelled CC0 on Kaggle. The images were collected from public web pages (some stock-photo watermarks), so the original photos may have other owners. Used for training only, not redistributed | 581 of 1,350 kept |
| Tangerine photos collected by hand from public web pages (missing in the Kaggle set) | web-train / web-val, Experiment 3 | Public web pages; source URLs were not recorded. Not redistributed | 37 of 38 kept |

- **Class mapping:** 79 Fruits-360 folders → my 10 classes (`CLASS_MAP` in `scripts/prepare_data.py`); 9
  Kaggle folders → my classes, quince not used.
- **Splits** (`data/splits/`): Fruits-360 is split **by folder** (one folder = one physical fruit filmed while
  rotating), so the same fruit is never in train and val. Classes with fewer than 3 folders are split by the
  Fruits-360 Training / Test part. At most 500 train and 150 val images per class. Web photos: per class
  70% web-train / 30% web-val (seed 42): 433 / 185.
- **Web photo cleaning** (`data/web_review.csv`, one row per photo with keep/reason): keep real photos with at
  least one whole fruit of the class; remove drawings, cut-outs, wrong or mixed fruit, slices only, trees,
  watermarks/text, dishes/juice, faces, video frames and near-duplicates.
- **Leakage checks** (`data/leakage_check.csv`, dHash distance, near-copy = ≤ 10):
  173 val images that were near-copies of train images were removed; 0 of 339 phone photos are near-copies of
  a Fruits-360 train/val image (closest distance 62) or of a web photo (closest distance 60).
- **No synthetic data** is used anywhere.

## Models and training

| | Small CNN (baseline) | ResNet-18 (fine-tuned) |
|---|---|---|
| Start | random weights | ImageNet weights (torchvision `IMAGENET1K_V1`) |
| Layers | 3 × (conv 3×3 → BatchNorm → ReLU → max-pool), 32/64/128 filters, average pool, linear | ResNet-18, last layer replaced: 512 → 10 |
| Weights | 94,986 | 11,181,642 |
| Learning rate | 0.001 | 0.0001 |

Same for both: input 100×100 (short side resized to 100, centre crop), ImageNet normalisation, Adam,
cross-entropy, batch 64, 10 epochs, the epoch with the best validation macro-F1 is kept, seeds 1, 2, 3,
deterministic cuDNN. Augmentation (Experiments 2–3, training images only): random resized crop, rotation /
shift / zoom, horizontal flip, colour jitter (`AUGMENT` in `scripts/common.py`). Experiment 3 uses each
web-train photo 5 times per epoch (`WEB_REPEAT`).

## How to reproduce

Hardware: NVIDIA GeForce GTX 1650 (4 GB), Windows 10. Python 3.10, torch 2.3.1+cu118, torchvision 0.18.1
(see `requirements.txt`). One training run takes about 4 minutes on this GPU.

```
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

python scripts/prepare_data.py                          # download data, make splits, leakage checks
python scripts/train.py --experiment exp1_baseline      # 6 runs: 2 models x 3 seeds
python scripts/train.py --experiment exp2_augment
python scripts/train.py --experiment exp3_web
python -m notebook analysis.ipynb                       # all tables, CIs and figures (Run All, ~40 s)
```

`prepare_data.py` downloads Fruits-360 with git (pinned commit) and the Kaggle set with `kagglehub` (no
account needed). The hand-collected tangerine photos are not in the repo (see Training data); they are kept
locally in `data/web/manual/tangerine/`.
A single run: `python scripts/train.py --experiment exp3_web --models resnet18 --seeds 2`.
Rebuild the phone test set from the original photos: see [`data/README.md`](data/README.md).

Each run folder `runs/<experiment>/<model>_seed<k>/` holds `config.json` (all settings), `log.csv` (one row per
epoch), `preds_val.csv` and `preds_phone.csv` (true label, prediction and the 10 logits for every image).
`model.pt` files are not in git; download them from the
[GitHub Releases page](https://github.com/DzoTo/DL-Final-Project/releases) into the same folders.

**Live demo:** open `analysis.ipynb` and run the first cell (section 0). It needs only
`runs/exp3_web/resnet18_seed2/model.pt` and `results/analysis_settings.json`. Change `IMAGE_PATH` to any photo;
it prints the logits, probabilities after temperature scaling, and the answer or "not sure".

## Repository layout

```
analysis.ipynb            all evaluation: F1 tables, bootstrap CIs, calibration, selective prediction,
                          conditions, failure gallery, live demo
scripts/
  build_test_set.py       phone originals -> data/test_phone/ (+ metadata.csv)
  make_review_sheets.py   contact sheets for checking the test labels by eye
  prepare_data.py         training data: download, splits, web photos, leakage checks
  common.py               shared code: classes, image loading, models, macro-F1
  train.py                training; experiments exp1_baseline / exp2_augment / exp3_web
data/
  test_phone/             my phone test set (never used for training or choices), see data/README.md
  labels_manual.csv       hand labels for the test set
  splits/                 train.csv, val.csv (Fruits-360), web_train.csv, web_val.csv
  web_review.csv          cleaning decision for every web photo
  leakage_check.csv       near-duplicate checks
runs/                     one folder per training run (config, log, predictions)
results/                  numbers and figures from analysis.ipynb
report/                   report (PDF + Word source), slides, report figures
RESULTS_HISTORY.md        plan and results of every experiment, in order
EXPERIMENT_LOG.md         problems, fixes and decisions
```

## Report and slides

`report/report.pdf` (2 pages) and `report/slides.pptx` / `report/slides.pdf` (5 slides, speaker notes in the
.pptx). Editable source of the report: `report/report.docx`.

## AI use

I used Claude (Anthropic) as an AI assistant throughout the project. It helped me generate the code for the scripts
and the analysis notebook, pre-filled the per-photo condition labels of my test set, which I then checked and
corrected, and helped draft the documentation, the report and the slides. Every step was discussed with the
assistant before it was done, and I reviewed all of its work; the decisions (data sources, cleaning rules, splits,
experiments, models, thresholds) were mine. I took all test photos, collected the tangerine training photos, ran
all training and checked the results. I also tried to generate synthetic training images with Gemini, but could not
finish them for all classes because of the usage limit, so no synthetic data was used.
