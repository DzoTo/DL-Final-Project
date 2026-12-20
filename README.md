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

## Repository layout

- `data/test_phone/`: phone test set (339 images + `metadata.csv`), see [`data/README.md`](data/README.md)
- `data/labels_manual.csv`: hand labels for the test set
- `scripts/`: data preparation (and later training and evaluation) scripts
- `requirements.txt`: Python packages (Python 3.10)

## How to reproduce

Rebuild the test set from the original photos (kept locally, not in the repo):

```
pip install -r requirements.txt
python scripts/build_test_set.py
```

Training and evaluation commands will be added here.

## Results

Added after training.

## AI use

Added with the report.
