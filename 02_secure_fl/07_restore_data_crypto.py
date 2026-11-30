# Extracted from FL_Training_Final (3).ipynb, zero-based cells 73–85.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 73
# STEP 13.25: AUDIT ORIGINAL FL TRAINING VARIABLES

required_variables = [
    "client_loaders",
    "global_model",
    "cached_val_loader",
    "CLASS_NAMES",
    "NUM_CLIENTS",
    "LOCAL_EPOCHS",
    "LEARNING_RATE",
    "MOMENTUM",
    "BATCH_SIZE",
    "MODEL_STATE_KEYS",
    "BACKEND_CONFIG"
]

print("=" * 65)
print("ORIGINAL FEDERATED LEARNING VARIABLE AUDIT")
print("=" * 65)

for variable in required_variables:
    available = variable in globals()
    print(f"{variable}: {'AVAILABLE' if available else 'NOT AVAILABLE'}")

if "client_loaders" in globals():
    print("\nNumber of client loaders:", len(client_loaders))

if "global_model" in globals():
    print("Global model architecture:", type(global_model).__name__)

print("\nAudit completed.")


# %% Cell 74
# STEP 13.26A: INSPECT PATIENT-AWARE PARTITION STRUCTURE

import pandas as pd

manifest = pd.read_csv(MANIFEST_PATH)

print("=" * 65)
print("PATIENT-AWARE MANIFEST INSPECTION")
print("=" * 65)

for column in [
    "patient_id",
    "group_id",
    "fold",
    "original_split",
    "split",
    "source",
    "label"
]:
    print(f"\n{column}:")
    print("Unique values:", manifest[column].nunique())
    print(manifest[column].value_counts().head(15))

print("\nSample records:")
display(manifest.head(10))

print("\nManifest inspection completed.")


# %% Cell 75
# STEP 13.27: RECOVER ORIGINAL CLIENT PARTITIONING LOGIC

import os
import glob
import json

notebook_matches = glob.glob(
    "/content/drive/MyDrive/**/FL_Training_Final.ipynb",
    recursive=True
)

print("Matching notebooks:", len(notebook_matches))

if not notebook_matches:
    raise FileNotFoundError("FL_Training_Final.ipynb not found in Google Drive")

NOTEBOOK_PATH = notebook_matches[0]

with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
    notebook_data = json.load(f)

search_terms = [
    "client_loaders",
    "client_datasets",
    "NUM_CLIENTS",
    "group_id",
    "patient_id",
    "DataLoader",
    "partition",
    "train_test_split"
]

print("\nNotebook:", NOTEBOOK_PATH)
print("\nMatching code cells:\n")

for cell_index, cell in enumerate(notebook_data["cells"]):
    if cell.get("cell_type") != "code":
        continue

    source = "".join(cell.get("source", []))

    if any(term in source for term in search_terms):
        print("\n" + "=" * 65)
        print("CELL INDEX:", cell_index)
        print("=" * 65)
        print(source[:7000])


# %% Cell 76
# STEP 13.28: RECOVER ORIGINAL DATAFRAME PREPARATION

import json

with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
    notebook_data = json.load(f)

search_terms = [
    "train_df",
    "val_df",
    "test_df",
    "cached_paths",
    "MANIFEST_PATH",
    "brain_tumor_patient_aware_split_manifest",
    "read_csv"
]

for cell_index, cell in enumerate(notebook_data["cells"]):

    if cell.get("cell_type") != "code":
        continue

    source = "".join(cell.get("source", []))

    if any(term in source for term in search_terms):

        print("\n" + "=" * 65)
        print("CELL INDEX:", cell_index)
        print("=" * 65)
        print(source)

print("\nOriginal dataframe preparation inspection completed.")


# %% Cell 77
# STEP 13.29: RESTORE ORIGINAL DATAFRAME SPLITS

import os
import pandas as pd

# Load the original manifest
df = pd.read_csv(MANIFEST_PATH)

# Recreate the exact original splits
train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
val_df = df[df["split"] == "validation"].copy().reset_index(drop=True)
test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

print("=" * 65)
print("ORIGINAL DATAFRAME SPLITS RESTORED")
print("=" * 65)

print("Training records:", len(train_df))
print("Validation records:", len(val_df))
print("Testing records:", len(test_df))

# Verify image availability
all_paths = df["image_path"].apply(os.path.isfile)

print("\nImage availability:")
print("Accessible images:", all_paths.sum())
print("Missing images:", (~all_paths).sum())

print("\nSplit totals verified:",
      len(train_df) + len(val_df) + len(test_df) == len(df))

assert len(train_df) == 4469
assert len(val_df) == 1424
assert len(test_df) == 1420
assert all_paths.all(), "Some dataset image paths are inaccessible."

print("\nDATAFRAME RESTORATION: SUCCESS")


# %% Cell 78
# STEP 13.30: RESTORE ORIGINAL IMAGE PREPROCESSING

import h5py
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]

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


print("Original image preprocessing restored.")
print("Supported formats: .mat and regular image files")
print("Classes:", CLASS_NAMES)
print("Dataset class:", BrainTumorDataset.__name__)


# %% Cell 79
# STEP 13.31: RECREATE PATIENT-AWARE CLIENT PARTITIONS

from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

NUM_CLIENTS = 10
BATCH_SIZE = 32

sgkf = StratifiedGroupKFold(
    n_splits=NUM_CLIENTS,
    shuffle=True,
    random_state=42
)

client_loaders = {}
client_groups = {}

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

    client_groups[client_id] = set(client_df["group_id"])

    print(f"Client {client_id}: {len(client_dataset)} images")

# Verify group isolation
overlap_count = 0

for i in range(NUM_CLIENTS):
    for j in range(i + 1, NUM_CLIENTS):
        overlap_count += len(client_groups[i] & client_groups[j])

total_partitioned = sum(
    len(loader.dataset) for loader in client_loaders.values()
)

print("\n" + "=" * 55)
print("CLIENT PARTITION VERIFICATION")
print("=" * 55)

print("Total clients:", len(client_loaders))
print("Training images:", len(train_df))
print("Partitioned images:", total_partitioned)
print("Cross-client group overlaps:", overlap_count)

assert len(client_loaders) == NUM_CLIENTS
assert total_partitioned == len(train_df)
assert overlap_count == 0

print("\nPATIENT-AWARE PARTITIONING: SUCCESS")


# %% Cell 80
# STEP 13.32: CACHE VALIDATION IMAGES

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

print("=" * 55)
print("VALIDATION IMAGE CACHE")
print("=" * 55)

print("Images cached:", len(cached_paths))
print("Cache directory:", LOCAL_VALIDATION_DIR)
print("Time taken:", round(time.time() - start, 2), "seconds")

assert len(cached_paths) == len(val_df)
assert all(os.path.isfile(path) for path in cached_paths)

print("\nVALIDATION CACHE: SUCCESS")


# %% Cell 81
# STEP 13.33: CREATE CENTRALIZED VALIDATION LOADER

from torch.utils.data import DataLoader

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

print("=" * 55)
print("CENTRALIZED VALIDATION LOADER READY")
print("=" * 55)

print("Validation images:", len(cached_val_dataset))
print("Validation batches:", len(cached_val_loader))
print("Batch size:", 32)
print("Workers:", 2)


# %% Cell 82
# STEP 13.34: MODEL AND VALIDATION PIPELINE CHECK

import torch

model.eval()

images, labels = next(iter(cached_val_loader))
images = images.to(DEVICE)
labels = labels.to(DEVICE)

with torch.no_grad():
    outputs = model(images)

predictions = torch.argmax(outputs, dim=1)

print("=" * 55)
print("MODEL AND VALIDATION PIPELINE CHECK")
print("=" * 55)

print("Model:", model.__class__.__name__)
print("Checkpoint: Round 10")
print("Device:", DEVICE)
print("Input batch shape:", tuple(images.shape))
print("Output shape:", tuple(outputs.shape))
print("Labels shape:", tuple(labels.shape))
print("Predictions generated:", len(predictions))

assert outputs.shape == (len(images), len(CLASS_NAMES))
assert len(predictions) == len(labels)

print("\nPIPELINE READINESS: SUCCESS")


# %% Cell 83
# STEP 13.35: VERIFY SECURE COMMUNICATION MODULE

import os
import sys
import inspect

SECURE_MODULE_DIR = os.path.join(
    PROJECT_DIR,
    "secure_updates"
)

if SECURE_MODULE_DIR not in sys.path:
    sys.path.insert(0, SECURE_MODULE_DIR)

import secure_communication

print("=" * 60)
print("SECURE COMMUNICATION MODULE AUDIT")
print("=" * 60)

print("Module path:", secure_communication.__file__)

print("\nHospitalSender methods:")
print([
    name for name, _ in inspect.getmembers(
        secure_communication.HospitalSender,
        inspect.isfunction
    )
    if not name.startswith("_")
])

print("\nCentralServerReceiver methods:")
print([
    name for name, _ in inspect.getmembers(
        secure_communication.CentralServerReceiver,
        inspect.isfunction
    )
    if not name.startswith("_")
])

print("\nModule inspection completed.")


# %% Cell 84
# STEP 13.36: INSPECT CRYPTOGRAPHIC MODULE

import inspect
import secure_communication

print("=" * 65)
print("HOSPITAL SENDER CONSTRUCTOR")
print("=" * 65)
print(inspect.signature(secure_communication.HospitalSender))

print("\n" + "=" * 65)
print("SERVER RECEIVER CONSTRUCTOR")
print("=" * 65)
print(inspect.signature(secure_communication.CentralServerReceiver))

print("\n" + "=" * 65)
print("BINARY PACKET METHOD SIGNATURES")
print("=" * 65)

print(
    "Create:",
    inspect.signature(
        secure_communication.HospitalSender.create_binary_packet
    )
)

print(
    "Receive:",
    inspect.signature(
        secure_communication.CentralServerReceiver.receive_binary_packet
    )
)

print("\n" + "=" * 65)
print("MODULE SOURCE — FIRST 120 LINES")
print("=" * 65)

with open(secure_communication.__file__, "r", encoding="utf-8") as f:
    for line_number, line in enumerate(f, start=1):
        if line_number > 120:
            break
        print(f"{line_number:03}: {line}", end="")


# %% Cell 85
# STEP 13.37: INSPECT OQS KEY MANAGEMENT APIs

import inspect
import oqs

print("=" * 65)
print("FALCON-512 SIGNATURE API")
print("=" * 65)

print("Signature constructor:")
print(inspect.signature(oqs.Signature))

print("\nAvailable signature methods:")
print([
    name for name in dir(oqs.Signature)
    if not name.startswith("_")
])

print("\n" + "=" * 65)
print("KYBER512 KEY ENCAPSULATION API")
print("=" * 65)

print("KeyEncapsulation constructor:")
print(inspect.signature(oqs.KeyEncapsulation))

print("\nAvailable KEM methods:")
print([
    name for name in dir(oqs.KeyEncapsulation)
    if not name.startswith("_")
])

print("\nOQS API inspection completed.")
