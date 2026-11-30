# Extracted from FL_Training_Final (3).ipynb, zero-based cells 131–135.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 131

from google.colab import drive
drive.mount('/content/drive')

import os
import pandas as pd

PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

SECURE_EXPERIMENT_DIR = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "secure_fl_experiment"
)

SECURE_HISTORY_PATH = os.path.join(
    SECURE_EXPERIMENT_DIR,
    "results",
    "secure_federated_training_history.csv"
)

SECURE_CHECKPOINT_DIR = os.path.join(
    SECURE_EXPERIMENT_DIR,
    "checkpoints"
)

print("History file exists:", os.path.exists(SECURE_HISTORY_PATH))

for r in [11, 12, 13]:
    filename = (
        f"global_model_round_{r}.pth"
        if r == 11
        else f"secure_global_model_round_{r:02d}.pth"
    )
    path = os.path.join(SECURE_CHECKPOINT_DIR, filename)
    print(f"Round {r} checkpoint:", os.path.exists(path))


# %% Cell 132

# VERIFY ALL SECURE CHECKPOINTS

print("Secure checkpoint directory:")
print(SECURE_CHECKPOINT_DIR)

print("\nAvailable checkpoint files:")

for filename in sorted(os.listdir(SECURE_CHECKPOINT_DIR)):
    if filename.endswith(".pth"):
        path = os.path.join(SECURE_CHECKPOINT_DIR, filename)
        print(filename, "|", round(os.path.getsize(path) / (1024**2), 2), "MB")

print("\nExpected checkpoint verification:")

for r in [11, 12, 13]:
    filename = f"secure_global_model_round_{r:02d}.pth"
    path = os.path.join(SECURE_CHECKPOINT_DIR, filename)
    print(f"Round {r}: {os.path.exists(path)}")


# %% Cell 133

# STANDARDIZE SECURE FEDERATED TRAINING HISTORY

history = pd.read_csv(SECURE_HISTORY_PATH)

history["validation_loss"] = (
    history["validation_loss"].combine_first(
        history["val_loss"]
    )
)

history["validation_accuracy"] = (
    history["validation_accuracy"].combine_first(
        history["val_accuracy"]
    )
)

history = history[
    [
        "round",
        "validation_loss",
        "validation_accuracy",
        "validation_images"
    ]
].sort_values("round").reset_index(drop=True)

history.to_csv(
    SECURE_HISTORY_PATH,
    index=False
)

print("=" * 60)
print("SECURE TRAINING HISTORY")
print("=" * 60)

print(history.to_string(index=False))

print("\nHistory saved successfully.")


# %% Cell 134

# ============================================================
# FINAL TEST EVALUATION - SECURE FEDERATED MODEL ROUND 13
# CPU execution - no training
# ============================================================

import os
import io
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

# 1. PATHS AND CONFIGURATION

PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

MANIFEST_PATH = os.path.join(
    PROJECT_DIR,
    "manifests",
    "brain_tumor_patient_aware_split_manifest.csv"
)

ROUND13_CHECKPOINT = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "secure_fl_experiment",
    "checkpoints",
    "secure_global_model_round_13.pth"
)

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

DEVICE = torch.device("cpu")

assert os.path.exists(MANIFEST_PATH)
assert os.path.exists(ROUND13_CHECKPOINT)

# 2. LOAD UNTOUCHED TEST SPLIT

manifest = pd.read_csv(MANIFEST_PATH)

test_df = manifest[
    manifest["split"] == "test"
].copy().reset_index(drop=True)

assert len(test_df) == 1420

print("Test images:", len(test_df))

# 3. ORIGINAL MRI PREPROCESSING

def load_brain_image(image_path):

    if image_path.lower().endswith(".mat"):

        with h5py.File(image_path, "r") as f:
            image = np.array(f["cjdata/image"][:])

        image = image.astype(np.float32)

        min_val = image.min()
        max_val = image.max()

        if max_val > min_val:
            image = (
                (image - min_val) /
                (max_val - min_val)
            )
        else:
            image = np.zeros_like(
                image,
                dtype=np.float32
            )

        image = (
            (image * 255)
            .clip(0, 255)
            .astype(np.uint8)
        )

        return Image.fromarray(image).convert("RGB")

    return Image.open(image_path).convert("RGB")


# 4. ORIGINAL TRANSFORMATIONS

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# 5. TEST DATASET

class BrainTumorTestDataset(Dataset):

    def __init__(self, dataframe):
        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image = load_brain_image(row["image_path"])
        image = image_transform(image)

        label = CLASS_NAMES.index(row["label"])

        return image, label


test_dataset = BrainTumorTestDataset(test_df)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

# 6. LOAD ROUND 13 MODEL

checkpoint = torch.load(
    ROUND13_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

model = models.resnet18(weights=None)
model.fc = nn.Linear(
    model.fc.in_features,
    len(CLASS_NAMES)
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.to(DEVICE)
model.eval()

# 7. TEST EVALUATION

criterion = nn.CrossEntropyLoss(reduction="sum")

all_labels = []
all_predictions = []
total_loss = 0.0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        total_loss += criterion(
            outputs,
            labels
        ).item()

        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.numpy())

# 8. FINAL METRICS

test_loss = total_loss / len(test_dataset)

test_accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision, recall, f1, _ = (
    precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )
)

print("\n" + "=" * 65)
print("FINAL TEST RESULTS - ROUND 13")
print("=" * 65)

print("Test images:", len(test_dataset))
print(f"Test loss: {test_loss:.6f}")
print(f"Test accuracy: {test_accuracy * 100:.4f}%")
print(f"Weighted precision: {precision:.4f}")
print(f"Weighted recall: {recall:.4f}")
print(f"Weighted F1-score: {f1:.4f}")

# 9. CLASSIFICATION REPORT

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0
    )
)

# 10. CONFUSION MATRIX

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(CLASS_NAMES)))
)

print("CONFUSION MATRIX")
print(pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
))

print("\nFINAL TEST EVALUATION COMPLETED")


# %% Cell 135

# ============================================================
# STEP 1: SAVE FINAL MODEL EVALUATION ARTIFACTS
# ============================================================

import os
import json
import hashlib
import pandas as pd
from datetime import datetime, timezone
from sklearn.metrics import classification_report

# Project paths
PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

SECURE_EXPERIMENT_DIR = os.path.join(
    PROJECT_DIR, "secure_updates", "secure_fl_experiment"
)

AUDIT_DIR = os.path.join(
    SECURE_EXPERIMENT_DIR, "audit_logs"
)

CHECKPOINT_DIR = os.path.join(
    SECURE_EXPERIMENT_DIR, "checkpoints"
)

os.makedirs(AUDIT_DIR, exist_ok=True)

ROUND13_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "secure_global_model_round_13.pth"
)

# Verify checkpoint
assert os.path.exists(ROUND13_CHECKPOINT)

# Calculate SHA-256 of final checkpoint
sha256 = hashlib.sha256()

with open(ROUND13_CHECKPOINT, "rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        sha256.update(chunk)

model_hash = sha256.hexdigest()

# Generate classification report
report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(CLASS_NAMES))),
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

# Final evaluation record
final_report = {
    "experiment": "Multimodal Healthcare Intelligence",
    "model": "ResNet18",
    "federated_round": 13,
    "evaluation_type": "held_out_test",
    "test_images": len(test_dataset),
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "weighted_precision": float(precision),
    "weighted_recall": float(recall),
    "weighted_f1_score": float(f1),
    "class_names": CLASS_NAMES,
    "classification_report": report,
    "confusion_matrix": cm.tolist(),
    "checkpoint": os.path.basename(ROUND13_CHECKPOINT),
    "checkpoint_sha256": model_hash,
    "recorded_at_utc": datetime.now(timezone.utc).isoformat()
}

# Save JSON report
report_path = os.path.join(
    AUDIT_DIR,
    "round13_final_test_evaluation.json"
)

with open(report_path, "w") as f:
    json.dump(final_report, f, indent=4)

# Save confusion matrix
cm_path = os.path.join(
    AUDIT_DIR,
    "round13_confusion_matrix.csv"
)

pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(cm_path)

# Save classification report
classification_path = os.path.join(
    AUDIT_DIR,
    "round13_classification_report.csv"
)

pd.DataFrame(report).transpose().to_csv(
    classification_path
)

print("=" * 65)
print("FINAL EVALUATION ARTIFACTS SAVED")
print("=" * 65)

print("Test accuracy:", round(test_accuracy * 100, 4), "%")
print("Weighted F1:", round(f1, 4))
print("Checkpoint SHA-256:", model_hash)

print("\nSaved files:")
print(report_path)
print(cm_path)
print(classification_path)
