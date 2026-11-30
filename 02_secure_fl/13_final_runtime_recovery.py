# Extracted from FL_Training_Final (3).ipynb, zero-based cells 119–130.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 119
# RECOVERY STEP 1: MOUNT GOOGLE DRIVE AND VERIFY ROUND 11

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

SECURE_CHECKPOINT_DIR = os.path.join(
    SECURE_EXPERIMENT_DIR,
    "checkpoints"
)

SECURE_RESULTS_DIR = os.path.join(
    SECURE_EXPERIMENT_DIR,
    "results"
)

SECURE_AUDIT_DIR = os.path.join(
    SECURE_EXPERIMENT_DIR,
    "audit_logs"
)

ROUND11_CHECKPOINT = os.path.join(
    SECURE_CHECKPOINT_DIR,
    "secure_global_model_round_11.pth"
)

SECURE_HISTORY_PATH = os.path.join(
    SECURE_RESULTS_DIR,
    "secure_federated_training_history.csv"
)

REPLAY_DB = os.path.join(
    SECURE_EXPERIMENT_DIR,
    "flower_replay_protection.db"
)

print("=" * 65)
print("SECURE FL EXPERIMENT RECOVERY")
print("=" * 65)

assert os.path.exists(ROUND11_CHECKPOINT), "Round 11 checkpoint missing!"

print("\n[PASS] Round 11 checkpoint found")

print("Checkpoint:", ROUND11_CHECKPOINT)

if os.path.exists(SECURE_HISTORY_PATH):
    history_df = pd.read_csv(SECURE_HISTORY_PATH)
    print("\nSaved training history:")
    print(history_df.to_string(index=False))
else:
    print("\nWARNING: Training history not found.")

print("\nReplay database exists:", os.path.exists(REPLAY_DB))

print("\nAvailable secure checkpoints:")

for filename in sorted(os.listdir(SECURE_CHECKPOINT_DIR)):
    print("-", filename)

print("\n" + "=" * 65)
print("ROUND 11 RECOVERY FILES VERIFIED")
print("Next target: Rounds 12 and 13")
print("No training started.")
print("=" * 65)


# %% Cell 120
# RECOVERY STEP 2: CONSOLIDATED ENVIRONMENT RECOVERY

import os
import sys
import subprocess
import importlib.util
import json

print("=" * 65)
print("SECURE FL ENVIRONMENT RECOVERY")
print("=" * 65)

# 1. Install only missing dependencies
required = {
    "flwr": "flwr==1.42.0",
    "ray": "ray==2.55.1",
    "oqs": "liboqs-python==0.16.0.2",
    "Crypto": "pycryptodome"
}

missing = [
    package for module, package in required.items()
    if importlib.util.find_spec(module) is None
]

if missing:
    print("\nInstalling missing packages:", missing)

    if any("liboqs-python" in package for package in missing):
        subprocess.run(
            ["apt-get", "update", "-qq"],
            check=True
        )
        subprocess.run(
            ["apt-get", "install", "-y", "-qq",
             "build-essential", "cmake", "ninja-build", "libssl-dev"],
            check=True
        )

    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q"] + missing
    )
else:
    print("\nAll required packages are already installed.")

# 2. Restore imports
import torch
import torchvision
import numpy as np
import pandas as pd
import flwr as fl
import ray
import oqs
from Crypto.Cipher import AES

print("\nPACKAGE STATUS")
print("PyTorch:", torch.__version__)
print("Flower:", fl.__version__)
print("Ray:", ray.__version__)
print("CUDA available:", torch.cuda.is_available())
print("OQS available:", True)

# 3. Locate existing project assets
asset_names = [
    "brain_tumor_patient_aware_split_manifest.csv",
    "healthcare_fl_key_vault.json",
    "public_key_registry.json",
    "secure_communication_v2.py",
    "secure_global_model_round_11.pth",
    "flower_replay_protection.db"
]

found = {}

for root, dirs, files in os.walk(PROJECT_DIR):
    dirs[:] = [
        d for d in dirs
        if d not in [".git", "__pycache__"]
    ]

    for filename in asset_names:
        if filename in files:
            found[filename] = os.path.join(root, filename)

print("\nPROJECT ASSETS")

for filename in asset_names:
    path = found.get(filename)
    print(("[FOUND] " if path else "[MISSING] ") + filename)
    if path:
        print("        ", path)

# 4. Inspect key vault structure without displaying secrets
vault_path = found.get("healthcare_fl_key_vault.json")

if vault_path:
    with open(vault_path, "r") as f:
        vault_data = json.load(f)

    print("\nKEY VAULT STRUCTURE (KEY NAMES ONLY)")
    print(list(vault_data.keys()))

# 5. Inspect dataset manifest
manifest_path = found.get(
    "brain_tumor_patient_aware_split_manifest.csv"
)

if manifest_path:
    manifest = pd.read_csv(manifest_path)
    print("\nDATASET MANIFEST")
    print("Rows:", len(manifest))
    print("Columns:", manifest.columns.tolist())

print("\n" + "=" * 65)
print("ENVIRONMENT AND ASSET INSPECTION COMPLETED")
print("No training started.")
print("=" * 65)


# %% Cell 121
# RECOVERY STEP 3: RESTORE KEYS AND ROUND 11 MODEL

import os
import json
import base64
import getpass
import hashlib
import torch
import torch.nn as nn
import torchvision.models as models
from Crypto.Cipher import AES
from Crypto.Protocol.KDF import scrypt

SECURE_UPDATES_DIR = os.path.join(PROJECT_DIR, "secure_updates")

VAULT_PATH = os.path.join(
    SECURE_UPDATES_DIR, "healthcare_fl_key_vault.json"
)

REGISTRY_PATH = os.path.join(
    SECURE_UPDATES_DIR, "public_key_registry.json"
)

# Decode vault fields
with open(VAULT_PATH, "r") as f:
    vault = json.load(f)

def decode_field(value):
    if isinstance(value, str):
        return base64.b64decode(value)
    return bytes(value)

salt = decode_field(vault["salt"])
nonce = decode_field(vault["nonce"])
ciphertext = decode_field(vault["ciphertext"])
auth_tag = decode_field(vault["auth_tag"])

# Enter password privately
password = getpass.getpass("Enter your original key-vault password: ")

# Derive AES-256 key using the original scrypt configuration
derived_key = scrypt(
    password.encode("utf-8"),
    salt,
    32,
    N=2**14,
    r=8,
    p=1
)

# Authenticate and decrypt vault
cipher = AES.new(derived_key, AES.MODE_GCM, nonce=nonce)
vault_plaintext = cipher.decrypt_and_verify(ciphertext, auth_tag)

key_data = json.loads(vault_plaintext.decode("utf-8"))

# Restore identities
def restore_bytes(value):
    if isinstance(value, str):
        return base64.b64decode(value)
    return bytes(value)

# Fix structure access matching Step 13.39
server_public_key = restore_bytes(key_data["server"]["public_key"])
server_secret_key = restore_bytes(key_data["server"]["secret_key"])

hospital_public_keys = {
    k: restore_bytes(v["public_key"])
    for k, v in key_data["hospitals"].items()
}

hospital_private_keys = {
    k: restore_bytes(v["secret_key"])
    for k, v in key_data["hospitals"].items()
}

flower_client_keys = {}

for i in range(10):
    hospital_id = f"hospital_{i}"

    flower_client_keys[i] = {
        "hospital_id": hospital_id,
        "signing_secret_key": hospital_private_keys[hospital_id],
        "signing_public_key": hospital_public_keys[hospital_id],
        "server_public_key": server_public_key
    }

# Restore Round 11 model
ROUND11_CHECKPOINT = os.path.join(
    SECURE_CHECKPOINT_DIR,
    "secure_global_model_round_11.pth"
)

checkpoint = torch.load(
    ROUND11_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 4)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(DEVICE)
model.eval()

CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]

# Restore V2 module
import sys
import importlib

V2_MODULE_PATH = os.path.join(
    SECURE_UPDATES_DIR,
    "secure_communication_v2.py"
)

sys.path.insert(0, SECURE_UPDATES_DIR)

import secure_communication_v2 as secure_v2
importlib.reload(secure_v2)

print("\n" + "=" * 65)
print("CRYPTOGRAPHIC AND MODEL RECOVERY")
print("=" * 65)

print("Hospital identities:", len(hospital_private_keys))
print("Server Kyber512 identity: Restored")
print("Hospital Falcon-512 identities: Restored")
print("Round 11 model: Loaded")
print("Model architecture: ResNet18")
print("Model parameters:", sum(p.numel() for p in model.parameters()))
print("Device:", DEVICE)
print("V2 security module: Loaded")
print("Replay database preserved:", os.path.exists(REPLAY_DB))

assert len(hospital_private_keys) == 10
assert len(hospital_public_keys) == 10
assert os.path.exists(REPLAY_DB)

print("\nKEY AND MODEL RECOVERY: SUCCESS")


# %% Cell 122
print("Manifest split counts:")
print(manifest["split"].value_counts())

print("\nDataFrame sizes:")
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

print("\nDataset sizes:")
print("Client training images:", sum(len(loader.dataset) for loader in client_loaders.values()))
print("Cached validation images:", len(cached_val_dataset))
print("Cached validation loader batches:", len(cached_val_loader))


# %% Cell 123
print("Manifest split counts:")
print(manifest["split"].value_counts())

print("\nDataset sizes:")
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))
print("Cached validation:", len(cached_val_dataset))


# %% Cell 124
print("Validation DataFrame:", len(val_df))
print("Cached validation dataset:", len(cached_val_dataset))
print("Validation split counts:")
print(manifest["split"].value_counts().to_string())


# %% Cell 125
# Recreate the three DataFrames using the manifest's split column
train_df = manifest[manifest["split"].astype(str).str.strip().str.lower() == "train"].copy()
val_df = manifest[manifest["split"].astype(str).str.strip().str.lower() == "validation"].copy()
test_df = manifest[manifest["split"].astype(str).str.strip().str.lower() == "test"].copy()

# Recreate validation dataset and loader
cached_val_dataset = BrainTumorDataset(val_df, image_transform)

cached_val_loader = DataLoader(
    cached_val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

# Verify
assert len(train_df) == 4469
assert len(val_df) == 1424
assert len(test_df) == 1420
assert len(client_loaders) == 10

print("Dataset split corrected successfully!")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))
print("Client training images:", sum(len(loader.dataset) for loader in client_loaders.values()))


# %% Cell 126
# FIX: VERIFY CLIENT PARTITION GROUP ISOLATION

# Generate the splits once and store them
client_splits = list(
    splitter.split(
        train_df,
        train_df["label"],
        groups=train_df["group_id"]
    )
)

# Verify all ten client partitions
client_groups = []

for client_id, (_, indices) in enumerate(client_splits):

    client_df = train_df.iloc[indices]

    groups = set(client_df["group_id"])
    client_groups.append(groups)

    print(
        f"Client {client_id}: "
        f"{len(client_df)} images, "
        f"{len(groups)} groups"
    )

# Check group isolation
for i in range(NUM_CLIENTS):
    for j in range(i + 1, NUM_CLIENTS):

        assert client_groups[i].isdisjoint(client_groups[j]), (
            f"Group overlap between client {i} and client {j}"
        )

# Verify all clients and datasets
assert len(client_loaders) == 10
assert sum(
    len(loader.dataset)
    for loader in client_loaders.values()
) == 4469

assert len(cached_val_dataset) == 1424

print("\n" + "=" * 60)
print("DATASET RECOVERY: SUCCESS")
print("=" * 60)

print("Training images:", 4469)
print("Validation images:", 1424)
print("Test images:", len(test_df))
print("Clients:", NUM_CLIENTS)
print("Group isolation: PASSED")
print("Starting model: Round 11")


# %% Cell 127

# ============================================================
# RECOVERY STEP 4: RESTORE DATASET AND CLIENT PARTITIONS
# Original MRI preprocessing preserved
# ============================================================

import os
import h5py
import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import StratifiedGroupKFold

# ------------------------------------------------------------
# 1. LOAD ORIGINAL MANIFEST
# ------------------------------------------------------------

MANIFEST_PATH = os.path.join(
    PROJECT_DIR,
    "manifests",
    "brain_tumor_patient_aware_split_manifest.csv"
)

manifest = pd.read_csv(MANIFEST_PATH)

train_df = manifest[
    manifest["split"] == "train"
].copy()

val_df = manifest[
    manifest["split"] == "validation"
].copy()

test_df = manifest[
    manifest["split"] == "test"
].copy()

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

NUM_CLIENTS = 10
BATCH_SIZE = 32

# ------------------------------------------------------------
# 2. ORIGINAL MRI IMAGE PREPROCESSING
# ------------------------------------------------------------

def load_brain_image(image_path):

    if image_path.lower().endswith(".mat"):

        with h5py.File(image_path, "r") as f:
            image = np.array(f["cjdata/image"][:])

        image = image.astype(np.float32)

        # Original per-image min-max normalization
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

        image = Image.fromarray(image).convert("RGB")

    else:

        image = Image.open(
            image_path
        ).convert("RGB")

    return image


# ------------------------------------------------------------
# 3. ORIGINAL IMAGE TRANSFORMATIONS
# ------------------------------------------------------------

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ------------------------------------------------------------
# 4. BRAIN TUMOR DATASET
# ------------------------------------------------------------

class BrainTumorDataset(Dataset):

    def __init__(self, dataframe, transform=None):

        self.dataframe = dataframe.reset_index(
            drop=True
        )

        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image = load_brain_image(
            row["image_path"]
        )

        label = CLASS_TO_INDEX[
            row["label"]
        ]

        if self.transform:
            image = self.transform(image)

        return image, label


# ------------------------------------------------------------
# 5. RECREATE TEN CLIENT PARTITIONS
# ------------------------------------------------------------

splitter = StratifiedGroupKFold(
    n_splits=NUM_CLIENTS,
    shuffle=True,
    random_state=42
)

# Store generator output for reuse
client_splits = list(
    splitter.split(
        train_df,
        train_df["label"],
        groups=train_df["group_id"]
    )
)

client_loaders = {}
client_groups = {}

for client_id, (_, indices) in enumerate(client_splits):

    client_df = train_df.iloc[indices].copy()

    client_dataset = BrainTumorDataset(
        client_df,
        transform=image_transform
    )

    client_loaders[client_id] = DataLoader(
        client_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    client_groups[client_id] = set(
        client_df["group_id"]
    )

    print(
        f"Client {client_id}: "
        f"{len(client_dataset)} images, "
        f"{len(client_groups[client_id])} groups"
    )


# ------------------------------------------------------------
# 6. RESTORE CENTRALIZED VALIDATION LOADER
# ------------------------------------------------------------

cached_val_dataset = BrainTumorDataset(
    val_df,
    transform=image_transform
)

cached_val_loader = DataLoader(
    cached_val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


# ------------------------------------------------------------
# 7. VERIFY GROUP ISOLATION
# ------------------------------------------------------------

for i in range(NUM_CLIENTS):

    for j in range(i + 1, NUM_CLIENTS):

        assert client_groups[i].isdisjoint(
            client_groups[j]
        ), (
            f"Group overlap between clients {i} and {j}"
        )


# ------------------------------------------------------------
# 8. FINAL DATASET VERIFICATION
# ------------------------------------------------------------

assert len(train_df) == 4469
assert len(val_df) == 1424
assert len(test_df) == 1420

assert len(client_loaders) == 10

assert sum(
    len(loader.dataset)
    for loader in client_loaders.values()
) == 4469

assert len(cached_val_dataset) == 1424


# ------------------------------------------------------------
# 9. RECOVERY SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("DATASET RECOVERY: SUCCESS")
print("=" * 65)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Test images:", len(test_df))

print("Clients:", len(client_loaders))

print(
    "Client image counts:",
    [
        len(client_loaders[i].dataset)
        for i in range(NUM_CLIENTS)
    ]
)

print(
    "Total client images:",
    sum(
        len(loader.dataset)
        for loader in client_loaders.values()
    )
)

print(
    "Validation batches:",
    len(cached_val_loader)
)

print("Original MRI preprocessing: RESTORED")
print("Patient/group isolation: PASSED")
print("Starting global model: Round 11")


# %% Cell 128

# ROUND 11 BASELINE VALIDATION
# No training or model updates

round11_parameters = fl.common.parameters_to_ndarrays(
    initial_parameters
)

test_loss, test_metrics = secure_server_evaluate(
    server_round=0,
    parameters=round11_parameters,
    config={}
)

print("\nROUND 11 BASELINE VERIFICATION")
print("Validation loss:", round(test_loss, 6))
print(
    "Validation accuracy:",
    round(test_metrics["val_accuracy"] * 100, 4),
    "%"
)


# %% Cell 129

# FIX: CONVERT EXPECTED MODEL DTYPES TO NUMPY DTYPES

global_model_specs = {
    key: (
        tuple(value.shape),
        value.detach().cpu().numpy().dtype
    )
    for key, value in global_model.state_dict().items()
}

# Verify all 122 model tensors
for key, (shape, dtype) in global_model_specs.items():
    assert isinstance(dtype, np.dtype), (
        f"Invalid NumPy dtype for {key}: {dtype}"
    )

print("Model dtype validation corrected.")
print("Total model tensors:", len(global_model_specs))
print("Example dtype:", global_model_specs["conv1.weight"][1])
print("Dtype verification: PASSED")


# %% Cell 130

# RETRY SECURE FEDERATED TRAINING
# Starting from Round 11

training_start_time = time.time()

run_simulation(
    client_app=client_app,
    server_app=server_app,
    num_supernodes=NUM_CLIENTS,
    backend_config=BACKEND_CONFIG
)

training_elapsed = time.time() - training_start_time

print("\nTraining time:",
      round(training_elapsed / 60, 2), "minutes")

print("\nTraining history:")
print(pd.read_csv(SECURE_HISTORY_PATH).to_string(index=False))
