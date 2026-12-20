"""
Shared code, used by train.py AND by the analysis notebook, so both do exactly the same thing.

What is inside:
  CLASSES        the 10 class names; the position in the list is the class number (apple = 0 ...)
  load_image()   photo file  ->  tensor of 3 x 100 x 100 numbers
  FruitDataset   reads a CSV file and gives (image, class number) pairs
  SmallCNN       the from-scratch baseline model
  make_model()   builds "scratch" (SmallCNN) or "resnet18" (pretrained ResNet-18)
  predict()      runs a model over a dataset and returns the 10 scores (logits) per image
  macro_f1()     the main metric
"""

import csv
import os

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps
from torchvision import models, transforms


# ----------------------------------------------------------------------------------------------
# Classes and image settings
# ----------------------------------------------------------------------------------------------

# Fixed order. The model outputs 10 scores in exactly this order.
CLASSES = ["apple", "banana", "grape", "kiwi", "lemon",
           "orange", "pear", "persimmon", "pomegranate", "tangerine"]

IMAGE_SIZE = 100   # Fruits-360 images are 100 x 100, so every image becomes 100 x 100

# Colour normalisation used by ImageNet (the data ResNet-18 was pretrained on).
# One number per colour channel: red, green, blue. I use it for both models, to keep them equal.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Augmentation (Experiment 2): random changes to TRAINING images only, a new random change every epoch.
# Applied one after another, from top to bottom.
AUGMENT = transforms.Compose([
    # Cut a random piece (60-100% of the image) and resize it back to 100 x 100 -> slight zoom in.
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
    # Rotate up to 30 degrees, shift up to 15%, shrink to 40-100% size. Empty area is filled white.
    transforms.RandomAffine(degrees=30, translate=(0.15, 0.15), scale=(0.4, 1.0),
                            fill=(255, 255, 255)),
    # Mirror left-right with 50% chance.
    transforms.RandomHorizontalFlip(),
    # Change brightness, contrast, colour strength a lot; colour tone (hue) only a little.
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),
])


# ----------------------------------------------------------------------------------------------
# Loading one image
# ----------------------------------------------------------------------------------------------

def load_image(path, augment=False):
    image = Image.open(path)

    # Phone photos may store "rotate me" in EXIF. This applies it (my test copies are already
    # upright, so there it changes nothing; it matters for raw phone photos in the live demo).
    image = ImageOps.exif_transpose(image)

    # Always 3 colour channels (some images could be grey or have a transparency channel).
    image = image.convert("RGB")

    # Phone photos are big (e.g. 961 x 1280). Make them 100 x 100 like the training images:
    #   1. shrink so the SHORT side is 100 (keeps the shape, e.g. 961 x 1280 -> 100 x 133)
    #   2. cut out the 100 x 100 square in the centre (the fruit is usually in the middle)
    # Fruits-360 images are already 100 x 100, so for them nothing happens here.
    if image.size != (IMAGE_SIZE, IMAGE_SIZE):
        image = TF.resize(image, IMAGE_SIZE)
        image = TF.center_crop(image, IMAGE_SIZE)

    # Only for training images in Experiment 2: random changes (see AUGMENT above).
    if augment:
        image = AUGMENT(image)

    # Picture -> numbers: a tensor of shape 3 x 100 x 100, values between 0 and 1.
    tensor = TF.to_tensor(image)

    # Normalise each colour channel: (value - mean) / std  -> values roughly between -2 and 2.
    tensor = TF.normalize(tensor, MEAN, STD)
    return tensor


# ----------------------------------------------------------------------------------------------
# Dataset: a list of (image, class number) pairs, read from a CSV file
# ----------------------------------------------------------------------------------------------

class FruitDataset(torch.utils.data.Dataset):
    # csv_path:     a CSV with at least the columns "path" and "label"
    # image_folder: folder that the paths in the CSV are relative to
    #               ("" for train/val, "data/test_phone" for the phone photos)
    # augment:      True only for the training set in Experiment 2
    def __init__(self, csv_path, image_folder="", augment=False):
        with open(csv_path, encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.image_folder = image_folder
        self.augment = augment

    # How many images are in the dataset.
    def __len__(self):
        return len(self.rows)

    # Give image number i: the tensor and the class number (0 - 9).
    def __getitem__(self, i):
        row = self.rows[i]
        path = os.path.join(self.image_folder, row["path"])
        image = load_image(path, self.augment)
        label = CLASSES.index(row["label"])
        return image, label

    # The file path of image number i (used when saving predictions).
    def path_of(self, i):
        return os.path.join(self.image_folder, self.rows[i]["path"]).replace("\\", "/")


# ----------------------------------------------------------------------------------------------
# Model 1: small CNN, trained from scratch (random start)
# ----------------------------------------------------------------------------------------------

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # One block = convolution -> BatchNorm -> ReLU -> max-pool.
        # Conv2d(in, out, 3, padding=1): "out" filters of size 3 x 3 x in. padding=1 keeps the size.
        # MaxPool2d(2): keeps the biggest value of each 2 x 2 square -> width and height halve.
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),    # 32 filters look at R, G, B
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),   # 64 filters look at the 32 maps
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # 128 filters look at the 64 maps
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # Average of each map -> one number per map, then 128 numbers -> 10 class scores.
        self.average = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, len(CLASSES))

    # forward = what happens to a batch of images. Shapes are for ONE image.
    def forward(self, x):          # x:   3 x 100 x 100
        x = self.block1(x)         #     32 x  50 x  50   edges, colours
        x = self.block2(x)         #     64 x  25 x  25   textures
        x = self.block3(x)         #    128 x  12 x  12   parts, shapes
        x = self.average(x)        #    128 x   1 x   1
        x = torch.flatten(x, 1)    #    128
        x = self.classifier(x)     #     10 scores (logits)
        return x


# ----------------------------------------------------------------------------------------------
# Build a model by name
# ----------------------------------------------------------------------------------------------

def make_model(name, pretrained=True):
    # pretrained=True:  training (start from the ImageNet weights).
    # pretrained=False: demo / analysis (my own trained weights from model.pt are loaded right after,
    #                   so the ImageNet weights are not needed; works offline).
    if name == "scratch":
        return SmallCNN()

    if name == "resnet18":
        if pretrained:
            # ResNet-18 with weights pretrained on ImageNet (downloaded once, about 45 MB).
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            model = models.resnet18(weights=None)
        # Its last layer gives 1000 scores (ImageNet classes). Replace it: 512 features -> 10 scores.
        # This new layer starts random; all other layers start from the pretrained weights.
        model.fc = nn.Linear(512, len(CLASSES))
        return model

    raise ValueError("unknown model name: " + name)


# ----------------------------------------------------------------------------------------------
# Prediction: run the model over a dataset, collect the scores
# ----------------------------------------------------------------------------------------------

def predict(model, loader, device):
    model.eval()                  # evaluation mode: BatchNorm uses its stored averages
    all_logits = []
    all_labels = []
    with torch.no_grad():         # no gradients needed, we are not learning here (faster)
        for images, labels in loader:
            logits = model(images.to(device))
            all_logits.append(logits.cpu())
            all_labels.append(labels)
    # Glue the batches together: logits N x 10, labels N.
    return torch.cat(all_logits), torch.cat(all_labels)


# ----------------------------------------------------------------------------------------------
# Main metric: macro-F1
# ----------------------------------------------------------------------------------------------

def macro_f1(true_labels, predicted_labels):
    # true_labels, predicted_labels: lists of class numbers (0 - 9), same length.
    # F1 is computed for each class separately, then the 10 values are averaged.
    # So a small class (e.g. 27 bananas) counts as much as a big one (55 apples).
    f1_per_class = []
    for k in range(len(CLASSES)):
        tp = 0   # true positive:  really k, predicted k
        fp = 0   # false positive: predicted k, but really something else
        fn = 0   # false negative: really k, but predicted something else
        for true, pred in zip(true_labels, predicted_labels):
            if true == k and pred == k:
                tp += 1
            elif pred == k:
                fp += 1
            elif true == k:
                fn += 1

        if tp == 0:
            f1 = 0.0
        else:
            precision = tp / (tp + fp)   # of all "k" predictions, how many were right
            recall = tp / (tp + fn)      # of all real k images, how many were found
            f1 = 2 * precision * recall / (precision + recall)
        f1_per_class.append(f1)

    return sum(f1_per_class) / len(f1_per_class)
