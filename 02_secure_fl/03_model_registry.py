# Extracted from FL_Training_Final (3).ipynb, zero-based cells 27–32.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 27
# ============================================
# EXTERNAL IMAGE TESTING
# STEP 1: LOAD FINAL ROUND 10 MODEL
# ============================================

import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Project paths
PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

CHECKPOINT_PATH = os.path.join(
    PROJECT_DIR,
    "checkpoints",
    "global_model_round_10.pth"
)

# Classes
CLASS_NAMES = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

# Device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

# Reconstruct ResNet18
model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(CLASS_NAMES)
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model = model.to(DEVICE)
model.eval()

# Same preprocessing used during training
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

print("ROUND 10 MODEL LOADED SUCCESSFULLY")
print("=" * 45)
print("Architecture: ResNet18")
print("Checkpoint round:", checkpoint["round"])
print("Validation accuracy:", checkpoint["validation_accuracy"])
print("Device:", DEVICE)
print("Classes:", CLASS_NAMES)


# %% Cell 28
# ============================================
# STEP 2: UPLOAD EXTERNAL MRI IMAGE
# ============================================

from google.colab import files

uploaded = files.upload()

if not uploaded:
    raise ValueError("No image uploaded.")

external_image_path = next(iter(uploaded.keys()))

print("Image uploaded:", external_image_path)


# %% Cell 29
# ============================================
# STEP 3: PREDICT EXTERNAL MRI IMAGE
# ============================================

image = Image.open(external_image_path).convert("RGB")

input_tensor = image_transform(image).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    outputs = model(input_tensor)
    probabilities = torch.softmax(outputs, dim=1)[0]

predicted_index = torch.argmax(probabilities).item()
predicted_class = CLASS_NAMES[predicted_index]
confidence = probabilities[predicted_index].item() * 100

# Display the image and prediction
plt.figure(figsize=(6, 6))
plt.imshow(image)
plt.axis("off")
plt.title(f"Prediction: {predicted_class} ({confidence:.2f}%)")
plt.show()

print("EXTERNAL MRI PREDICTION")
print("-" * 40)
print("Predicted Class:", predicted_class)
print(f"Model Confidence: {confidence:.2f}%")

print("\nClass-wise Probabilities:")
for class_name, probability in zip(CLASS_NAMES, probabilities.cpu().numpy()):
    print(f"{class_name}: {probability * 100:.2f}%")


# %% Cell 30

# ============================================
# STEP 1: RESTORE ROUND 10 GLOBAL MODEL
# ============================================

import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from google.colab import drive

# Connect Google Drive
drive.mount('/content/drive')

# Project paths
PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

CHECKPOINT_PATH = os.path.join(
    PROJECT_DIR,
    "checkpoints",
    "global_model_round_10.pth"
)

# Verify checkpoint
if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Round 10 checkpoint not found: {CHECKPOINT_PATH}"
    )

# Configuration
CLASS_NAMES = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

# Reconstruct ResNet18
model = models.resnet18(weights=None)
model.fc = nn.Linear(
    model.fc.in_features,
    len(CLASS_NAMES)
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model = model.to(DEVICE)
model.eval()

# Image preprocessing
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

print("=" * 50)
print("ROUND 10 GLOBAL MODEL RESTORED")
print("=" * 50)
print("Architecture:", "ResNet18")
print("Checkpoint round:", checkpoint.get("round"))
print("Validation accuracy:",
      checkpoint.get("validation_accuracy"))
print("Device:", DEVICE)
print("Classes:", CLASS_NAMES)
print("Model parameters:", sum(p.numel() for p in model.parameters()))
print("=" * 50)


# %% Cell 31
# ============================================
# STEP 2: PREPARE PROJECT STRUCTURE
# ============================================

import os

NEW_DIRECTORIES = [
    "centralized_fl",
    "cryptography",
    "blockchain",
    "secure_updates",
    "audit_logs"
]

for directory in NEW_DIRECTORIES:
    path = os.path.join(PROJECT_DIR, directory)
    os.makedirs(path, exist_ok=True)
    print("Ready:", path)

print("\nExisting project folders:")
for folder in sorted(os.listdir(PROJECT_DIR)):
    if os.path.isdir(os.path.join(PROJECT_DIR, folder)):
        print(" -", folder)

print("\nProject structure prepared successfully.")


# %% Cell 32

# ============================================
# STEP 3: CENTRALIZED MODEL REGISTRY
# ============================================

import os
import json
import hashlib
from datetime import datetime, timezone

# Calculate SHA-256 hash of the original checkpoint
sha256 = hashlib.sha256()

with open(CHECKPOINT_PATH, "rb") as file:
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        sha256.update(chunk)

MODEL_HASH = sha256.hexdigest()

# Model registry metadata
model_metadata = {
    "model_id": "brain-tumor-resnet18",
    "model_version": "global_round_10",
    "architecture": "ResNet18",
    "checkpoint_file": "global_model_round_10.pth",
    "training_round": checkpoint.get("round"),
    "validation_accuracy": checkpoint.get("validation_accuracy"),
    "num_parameters": sum(p.numel() for p in model.parameters()),
    "classes": CLASS_NAMES,
    "sha256": MODEL_HASH,
    "registered_at": datetime.now(timezone.utc).isoformat()
}

# Save registry entry
REGISTRY_PATH = os.path.join(
    PROJECT_DIR,
    "centralized_fl",
    "model_registry.json"
)

with open(REGISTRY_PATH, "w") as file:
    json.dump(model_metadata, file, indent=4)

print("=" * 55)
print("GLOBAL MODEL REGISTERED SUCCESSFULLY")
print("=" * 55)
print("Model ID:", model_metadata["model_id"])
print("Version:", model_metadata["model_version"])
print("SHA-256:", MODEL_HASH)
print("Validation accuracy:",
      f"{model_metadata['validation_accuracy']:.4f}%")
print("Registry saved:", REGISTRY_PATH)
print("=" * 55)
