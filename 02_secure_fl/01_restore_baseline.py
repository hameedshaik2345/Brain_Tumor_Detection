# Extracted from FL_Training_Final (3).ipynb, zero-based cells 0–19.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 0
# ============================================
# STEP 1: MOUNT GOOGLE DRIVE
# ============================================

from google.colab import drive
drive.mount("/content/drive")

import os

# Check both known project locations
PROJECT_CANDIDATES = [
    "/content/drive/MyDrive/Multimodal_Healthcare_FL",

    "/content/drive/MyDrive/Multimodal_Healthcare_FL-20261105T044919Z-1-001/Multimodal_Healthcare_FL"
]

print("\nPROJECT DIRECTORY VERIFICATION")
print("=" * 45)

for path in PROJECT_CANDIDATES:
    checkpoint_dir = os.path.join(path, "checkpoints")
    round7_path = os.path.join(
        checkpoint_dir,
        "global_model_round_07.pth"
    )

    print("\nProject:", path)
    print("Project exists:", os.path.isdir(path))
    print("Checkpoint directory:", os.path.isdir(checkpoint_dir))
    print("Round 7 checkpoint:", os.path.isfile(round7_path))


# %% Cell 1
# ============================================
# STEP 2: VERIFY PROJECT STRUCTURE
# ============================================

PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "checkpoints")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
MANIFEST_DIR = os.path.join(PROJECT_DIR, "manifests")
DATASET_DIR = os.path.join(PROJECT_DIR, "datasets")

directories = {
    "Checkpoints": CHECKPOINT_DIR,
    "Results": RESULTS_DIR,
    "Manifests": MANIFEST_DIR,
    "Datasets": DATASET_DIR
}

print("PROJECT STRUCTURE")
print("=" * 40)

for name, path in directories.items():
    print(f"{name}: {os.path.isdir(path)}")

print("\nCHECKPOINT FILES")
print("=" * 40)

for filename in sorted(os.listdir(CHECKPOINT_DIR)):
    if filename.endswith(".pth"):
        print(filename)

print("\nMANIFEST FILES")
print("=" * 40)

for filename in os.listdir(MANIFEST_DIR):
    print(filename)


# %% Cell 2
# ============================================
# STEP 3: LOAD PATIENT-AWARE MANIFEST
# ============================================

import pandas as pd

MANIFEST_PATH = os.path.join(
    MANIFEST_DIR,
    "brain_tumor_patient_aware_split_manifest.csv"
)

df = pd.read_csv(MANIFEST_PATH)

print("Manifest loaded successfully.")
print("Total records:", len(df))

print("\nSplit distribution:")
print(df["split"].value_counts())

print("\nClass distribution:")
print(pd.crosstab(df["split"], df["label"]))

print("\nOriginal image path:")
print(df["image_path"].iloc[0])

print("\nExisting image paths:",
      df["image_path"].apply(os.path.isfile).sum())


# %% Cell 3
# ============================================
# STEP 4: DATASET AND PREPROCESSING
# ============================================

import numpy as np
import h5py
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

CLASS_TO_INDEX = {
    name: index for index, name in enumerate(CLASS_NAMES)
}


def load_brain_image(image_path):

    if image_path.lower().endswith(".mat"):

        with h5py.File(image_path, "r") as f:
            image = np.array(f["cjdata/image"][:])

        image = image.astype(np.float32)

        min_val = image.min()
        max_val = image.max()

        if max_val > min_val:
            image = (image - min_val) / (max_val - min_val)
        else:
            image = np.zeros_like(image, dtype=np.float32)

        image = (image * 255).clip(0, 255).astype(np.uint8)
        image = Image.fromarray(image).convert("RGB")

    else:
        image = Image.open(image_path).convert("RGB")

    return image


image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class BrainTumorDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image = load_brain_image(row["image_path"])
        label = CLASS_TO_INDEX[row["label"]]

        if self.transform:
            image = self.transform(image)

        return image, label


print("Dataset and preprocessing pipeline defined.")
print("Number of classes:", len(CLASS_NAMES))
print("Input image size: 224 x 224")


# %% Cell 4
# ============================================
# STEP 5: CREATE DATASET SPLITS
# ============================================

train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
val_df = df[df["split"] == "validation"].copy().reset_index(drop=True)
test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

train_dataset = BrainTumorDataset(train_df, image_transform)
val_dataset = BrainTumorDataset(val_df, image_transform)
test_dataset = BrainTumorDataset(test_df, image_transform)

print("DATASET CREATION COMPLETE")
print("=" * 40)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images:", len(test_dataset))
print("Total images:", len(train_dataset) + len(val_dataset) + len(test_dataset))


# %% Cell 5
# ============================================
# STEP 6: CREATE DATALOADERS
# ============================================

BATCH_SIZE = 32

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print("DATALOADERS CREATED")
print("=" * 35)
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader))


# %% Cell 6
# ============================================
# STEP 7: PATIENT-AWARE CLIENT PARTITIONING
# ============================================

from sklearn.model_selection import StratifiedGroupKFold

NUM_CLIENTS = 10

sgkf = StratifiedGroupKFold(
    n_splits=NUM_CLIENTS,
    shuffle=True,
    random_state=42
)

client_loaders = {}

for client_id, (_, indices) in enumerate(
    sgkf.split(
        train_df,
        train_df["label"],
        groups=train_df["group_id"]
    )
):
    client_df = train_df.iloc[indices].copy()

    client_dataset = BrainTumorDataset(
        client_df,
        image_transform
    )

    client_loaders[client_id] = DataLoader(
        client_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    print(
        f"Client {client_id}: "
        f"{len(client_dataset)} images"
    )

print("\nTotal clients:", len(client_loaders))
print(
    "Total partitioned images:",
    sum(len(loader.dataset) for loader in client_loaders.values())
)


# %% Cell 7
# ============================================
# STEP 8: VERIFY CLIENT GROUP ISOLATION
# ============================================

client_groups = {}

for client_id, loader in client_loaders.items():
    client_groups[client_id] = set(
        loader.dataset.dataframe["group_id"]
    )

overlaps = []

for i in range(NUM_CLIENTS):
    for j in range(i + 1, NUM_CLIENTS):
        common = client_groups[i] & client_groups[j]

        if common:
            overlaps.append((i, j, len(common)))

print("GROUP ISOLATION VERIFICATION")
print("=" * 40)
print("Cross-client group overlaps:", len(overlaps))
print("Patient-aware isolation:", len(overlaps) == 0)

if overlaps:
    print("Overlapping groups:", overlaps)
else:
    print("All client partitions are isolated.")


# %% Cell 8
# ============================================
# STEP 9: RESTORE ROUND 7 CHECKPOINT
# ============================================

import torch
import torch.nn as nn
from torchvision import models

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ROUND7_PATH = os.path.join(
    CHECKPOINT_DIR,
    "global_model_round_07.pth"
)

checkpoint = torch.load(
    ROUND7_PATH,
    map_location="cpu",
    weights_only=False
)

global_model = models.resnet18(weights=None)

global_model.fc = nn.Linear(
    global_model.fc.in_features,
    len(CLASS_NAMES)
)

global_model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

global_model = global_model.to(DEVICE)
global_model.eval()

print("ROUND 7 MODEL RESTORED")
print("=" * 40)
print("Checkpoint round:", checkpoint["round"])
print("Architecture:", checkpoint["architecture"])
print("Validation accuracy:", checkpoint["validation_accuracy"])
print("Validation loss:", checkpoint["validation_loss"])
print("Device:", DEVICE)
print("GPU:", torch.cuda.get_device_name(0))


# %% Cell 9
# ============================================
# STEP 10: VERIFY ROUND 7 VALIDATION PERFORMANCE
# ============================================

import torch.nn.functional as F

def evaluate_global_model(model, data_loader):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = F.cross_entropy(outputs, labels)

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


round7_loss, round7_accuracy = evaluate_global_model(
    global_model,
    val_loader
)

print("ROUND 7 VALIDATION VERIFICATION")
print("=" * 45)
print(f"Saved accuracy:       {checkpoint['validation_accuracy']:.4f}%")
print(f"Re-evaluated accuracy: {round7_accuracy * 100:.4f}%")
print(f"Saved loss:           {checkpoint['validation_loss']:.6f}")
print(f"Re-evaluated loss:    {round7_loss:.6f}")


# %% Cell 10
# ============================================
# STEP 12: CACHE VALIDATION IMAGES LOCALLY
# ============================================

import os
import shutil
import time

LOCAL_VALIDATION_DIR = "/content/brain_tumor_validation"

os.makedirs(LOCAL_VALIDATION_DIR, exist_ok=True)

start = time.time()

cached_paths = []

for index, row in val_df.iterrows():
    source_path = row["image_path"]

    filename = f"{index}_{os.path.basename(source_path)}"
    destination_path = os.path.join(
        LOCAL_VALIDATION_DIR, filename
    )

    if not os.path.exists(destination_path):
        shutil.copy2(source_path, destination_path)

    cached_paths.append(destination_path)

print("VALIDATION IMAGE CACHING")
print("=" * 40)
print("Images cached:", len(cached_paths))
print("Cache directory:", LOCAL_VALIDATION_DIR)
print("Time taken:", round(time.time() - start, 2), "seconds")


# %% Cell 11
# ============================================
# STEP 13: CREATE LOCAL VALIDATION LOADER
# ============================================

cached_val_df = val_df.copy()

cached_val_df["image_path"] = cached_paths

cached_val_dataset = BrainTumorDataset(
    cached_val_df,
    transform=image_transform
)

cached_val_loader = DataLoader(
    cached_val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print("LOCAL VALIDATION LOADER READY")
print("=" * 40)
print("Images:", len(cached_val_dataset))
print("Batches:", len(cached_val_loader))
print("Workers:", 2)


# %% Cell 12
# ============================================
# STEP 14: ROUND 7 VALIDATION
# ============================================

start_time = time.time()

round7_loss, round7_accuracy = evaluate_global_model(
    global_model,
    cached_val_loader
)

elapsed = time.time() - start_time

print("ROUND 7 VALIDATION RESULTS")
print("=" * 45)
print(f"Saved accuracy:        {checkpoint['validation_accuracy']:.4f}%")
print(f"Re-evaluated accuracy: {round7_accuracy * 100:.4f}%")
print(f"Saved loss:            {checkpoint['validation_loss']:.6f}")
print(f"Re-evaluated loss:     {round7_loss:.6f}")
print(f"Evaluation time:       {elapsed:.2f} seconds")


# %% Cell 13
# ============================================
# STEP 15: INSPECT EXISTING TRAINING HISTORY
# ============================================

HISTORY_PATH = os.path.join(
    RESULTS_DIR,
    "federated_training_history.csv"
)

print("TRAINING HISTORY INSPECTION")
print("=" * 45)

if os.path.exists(HISTORY_PATH):
    history_df = pd.read_csv(HISTORY_PATH)

    print("History file found.")
    print("Recorded rounds:", len(history_df))
    print("\nSaved history:")
    display(history_df)

else:
    print("No training history CSV found.")

print("\nEXISTING CHECKPOINTS")
print("=" * 45)

for round_num in range(11):
    path = os.path.join(
        CHECKPOINT_DIR,
        f"global_model_round_{round_num:02d}.pth"
    )

    print(
        f"Round {round_num}:",
        "Available" if os.path.exists(path) else "Not found"
    )


# %% Cell 14
# ============================================
# STEP 16: INSPECT ROUND 7 CHECKPOINT
# ============================================

print("ROUND 7 CHECKPOINT STRUCTURE")
print("=" * 45)

print("Checkpoint keys:")
for key in checkpoint.keys():
    print("-", key)

print("\nModel state dictionary:")
state_dict = checkpoint["model_state_dict"]

print("Total tensors:", len(state_dict))

for key, value in list(state_dict.items())[:12]:
    print(
        f"{key:45s}",
        "Shape:", tuple(value.shape),
        "Dtype:", value.dtype
    )

print("\nTotal model parameters:",
      sum(p.numel() for p in global_model.parameters()))

print("Trainable parameters:",
      sum(p.numel() for p in global_model.parameters()
          if p.requires_grad))


# %% Cell 15
# ============================================
# STEP 17: INSPECT PROJECT CONFIGURATION FILES
# ============================================

print("PROJECT RESULTS FILES")
print("=" * 45)

for filename in os.listdir(RESULTS_DIR):
    print(filename)

print("\nPROJECT ROOT FILES")
print("=" * 45)

for filename in os.listdir(PROJECT_DIR):
    if filename.endswith((".json", ".yaml", ".yml", ".txt", ".py")):
        print(filename)


# %% Cell 16
# ============================================
# STEP 18: CHECK FEDERATED LEARNING ENVIRONMENT
# ============================================

import importlib.util
import torch

print("ENVIRONMENT CHECK")
print("=" * 45)

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

print("\nFlower installed:",
      importlib.util.find_spec("flwr") is not None)

print("Ray installed:",
      importlib.util.find_spec("ray") is not None)


# %% Cell 17
# ============================================
# STEP 21: VERIFY FLOWER AND RAY
# ============================================

import flwr as fl
import ray
import torch

print("FLOWER AND RAY VERIFICATION")
print("=" * 40)

print("Flower version:", fl.__version__)
print("Ray version:", ray.__version__)
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

print("\nFlower simulation available:",
      hasattr(fl.simulation, "run_simulation"))

print("FedAvg available:",
      hasattr(fl.server.strategy, "FedAvg"))


# %% Cell 18
# ============================================
# STEP 22: INSPECT FLOWER SIMULATION API
# ============================================

import inspect
import flwr as fl

print("FLOWER API INSPECTION")
print("=" * 45)

print("\nrun_simulation:")
print(inspect.signature(fl.simulation.run_simulation))

print("\nClientApp:")
print(inspect.signature(fl.client.ClientApp))

print("\nServerApp:")
print(inspect.signature(fl.server.ServerApp))

print("\nFedAvg:")
print(inspect.signature(fl.server.strategy.FedAvg))

print("\nServerConfig:")
print(inspect.signature(fl.server.ServerConfig))


# %% Cell 19
# ============================================
# STEP 23: INSPECT FLOWER CLIENT/SERVER CLASSES
# ============================================

import inspect
import flwr as fl

from flwr.compat.server.serverapp_components import ServerAppComponents

print("SERVER APP COMPONENTS")
print(inspect.signature(ServerAppComponents))

print("\nNUMPY CLIENT")
print(inspect.signature(fl.client.NumPyClient.to_client))

print("\nFLOWER CONTEXT")
from flwr.app import Context
print(inspect.signature(Context))

print("\nNUMPY PARAMETER CONVERSION")
print("ndarrays_to_parameters:",
      hasattr(fl.common, "ndarrays_to_parameters"))
print("parameters_to_ndarrays:",
      hasattr(fl.common, "parameters_to_ndarrays"))
