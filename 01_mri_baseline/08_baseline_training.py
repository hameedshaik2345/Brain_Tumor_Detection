# Extracted from Brain_Tumor_FL (1).ipynb, zero-based cells 85–104.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 85
from google.colab import drive
drive.mount('/content/drive')


# %% Cell 86
import os

PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

print("Project directory exists:", os.path.exists(PROJECT_DIR))

for folder in ["datasets", "manifests", "models", "checkpoints", "results"]:
    path = os.path.join(PROJECT_DIR, folder)
    print(f"{folder}: {'Available' if os.path.exists(path) else 'Missing'}")


# %% Cell 87
import os
import pandas as pd

PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

MANIFEST_PATH = os.path.join(
    PROJECT_DIR,
    "manifests",
    "brain_tumor_patient_aware_split_manifest.csv"
)

df = pd.read_csv(MANIFEST_PATH)

print("SAVED MANIFEST LOADED")
print("=" * 55)

print("Total records:", len(df))
print("\nSplit distribution:")
print(df["split"].value_counts())

train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
val_df = df[df["split"] == "validation"].copy().reset_index(drop=True)
test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

print("\nRecovered datasets:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("=" * 55)


# %% Cell 88
# ============================================================
# IMPORTS AND GPU INITIALIZATION
# ============================================================

import os
import copy
import time
import json
import random
import numpy as np
import pandas as pd
import h5py

import torch
import torch.nn as nn
import torch.optim as optim

import flwr as fl

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.model_selection import StratifiedGroupKFold

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("LIBRARIES INITIALIZED")
print("=" * 50)
print("Flower:", fl.__version__)
print("PyTorch:", torch.__version__)
print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("=" * 50)


# %% Cell 89
# ============================================================
# BRAIN MRI IMAGE PREPROCESSING
# ============================================================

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


# ImageNet normalization for pretrained ResNet18
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

CLASS_TO_INDEX = {
    name: index for index, name in enumerate(CLASS_NAMES)
}

INDEX_TO_CLASS = {
    index: name for name, index in CLASS_TO_INDEX.items()
}

print("Image preprocessing restored.")
print("Classes:", CLASS_NAMES)
print("Image size: 224 x 224")
print("Normalization: ImageNet")


# %% Cell 90
# ============================================================
# PYTORCH BRAIN TUMOR DATASET
# ============================================================

class BrainTumorDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = row["image_path"]
        label_name = row["label"]

        image = load_brain_image(image_path)

        label = CLASS_TO_INDEX[label_name]

        if self.transform:
            image = self.transform(image)

        return image, label


# Create datasets
train_dataset = BrainTumorDataset(
    train_df,
    transform=image_transform
)

val_dataset = BrainTumorDataset(
    val_df,
    transform=image_transform
)

test_dataset = BrainTumorDataset(
    test_df,
    transform=image_transform
)


# Verify dataset sizes and sample
sample_image, sample_label = train_dataset[0]

print("PYTORCH DATASETS CREATED")
print("=" * 50)

print("Training dataset:", len(train_dataset))
print("Validation dataset:", len(val_dataset))
print("Testing dataset:", len(test_dataset))

print("\nSample image shape:", sample_image.shape)
print("Sample label index:", sample_label)
print("Sample label name:", INDEX_TO_CLASS[sample_label])

print("=" * 50)


# %% Cell 91
# ============================================================
# RESNET18 MODEL INITIALIZATION
# ============================================================

# Load ImageNet pretrained ResNet18
global_model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

# Replace final fully connected layer for 4 classes
global_model.fc = nn.Linear(
    global_model.fc.in_features,
    len(CLASS_NAMES)
)

# Move model to GPU
global_model = global_model.to(DEVICE)

# Count parameters
total_parameters = sum(
    parameter.numel()
    for parameter in global_model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in global_model.parameters()
    if parameter.requires_grad
)

print("RESNET18 INITIALIZED")
print("=" * 50)

print("Architecture: ResNet18")
print("Pretrained weights: ImageNet")
print("Classification classes:", len(CLASS_NAMES))
print("Total parameters:", total_parameters)
print("Trainable parameters:", trainable_parameters)
print("Device:", DEVICE)

print("\nFinal classification layer:")
print(global_model.fc)

print("=" * 50)


# %% Cell 92
# ============================================================
# SAVE INITIAL GLOBAL MODEL PARAMETERS
# ============================================================

def get_model_parameters(model):
    return [
        val.detach().cpu().numpy()
        for _, val in model.state_dict().items()
    ]


def set_model_parameters(model, parameters):
    state_dict = model.state_dict()

    new_state_dict = {
        key: torch.tensor(
            value,
            dtype=state_dict[key].dtype
        )
        for key, value in zip(state_dict.keys(), parameters)
    }

    model.load_state_dict(new_state_dict, strict=True)


# Preserve original pretrained parameters
initial_parameters = get_model_parameters(global_model)

print("INITIAL MODEL PARAMETERS SAVED")
print("=" * 50)
print("Parameter arrays:", len(initial_parameters))
print("Total parameter elements:", sum(p.size for p in initial_parameters))
print("Model device:", next(global_model.parameters()).device)
print("=" * 50)


# %% Cell 93
# ============================================================
# FEDERATED CLIENT PARTITIONING
# ============================================================

NUM_CLIENTS = 10

client_splitter = StratifiedGroupKFold(
    n_splits=NUM_CLIENTS,
    shuffle=True,
    random_state=42
)

client_partitions = {}

for client_id, (_, indices) in enumerate(
    client_splitter.split(
        train_df,
        train_df["label"],
        groups=train_df["group_id"]
    )
):
    client_partitions[client_id] = (
        train_df.iloc[indices].reset_index(drop=True)
    )

# Verify partitions
total_records = sum(
    len(client_df)
    for client_df in client_partitions.values()
)

all_group_ids = [
    group_id
    for client_df in client_partitions.values()
    for group_id in client_df["group_id"]
]

print("CLIENT PARTITIONS CREATED")
print("=" * 55)

for client_id, client_df in client_partitions.items():
    print(
        f"Client {client_id}: {len(client_df)} images"
    )

print("=" * 55)
print("Total assigned images:", total_records)
print("Original training images:", len(train_df))
print("All records assigned exactly once:", total_records == len(train_df))
print(
    "No group shared between clients:",
    len(all_group_ids) == len(set(all_group_ids))
)


# %% Cell 94
# ============================================================
# VERIFY GROUP SEPARATION ACROSS CLIENTS
# ============================================================

client_group_sets = {
    client_id: set(client_df["group_id"])
    for client_id, client_df in client_partitions.items()
}

overlaps = []

for client_a in range(NUM_CLIENTS):
    for client_b in range(client_a + 1, NUM_CLIENTS):

        common_groups = (
            client_group_sets[client_a]
            & client_group_sets[client_b]
        )

        if common_groups:
            overlaps.append(
                (client_a, client_b, len(common_groups))
            )

print("CLIENT GROUP SEPARATION AUDIT")
print("=" * 55)

if not overlaps:
    print("No group overlap detected between clients.")
else:
    print("Group overlaps detected:")
    for client_a, client_b, count in overlaps:
        print(
            f"Client {client_a} and Client {client_b}: "
            f"{count} shared groups"
        )

print("\nGroup separation passed:", len(overlaps) == 0)
print("=" * 55)


# %% Cell 95
# ============================================================
# CREATE FEDERATED CLIENT DATALOADERS
# ============================================================

BATCH_SIZE = 32

client_loaders = {}

for client_id, client_df in client_partitions.items():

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

print("CLIENT DATALOADERS CREATED")
print("=" * 55)

for client_id, loader in client_loaders.items():
    print(
        f"Client {client_id}: "
        f"{len(loader.dataset)} images | "
        f"{len(loader)} batches"
    )

print("=" * 55)

print("Total images:",
      sum(len(loader.dataset) for loader in client_loaders.values()))

print("All DataLoaders valid:",
      all(isinstance(loader, DataLoader)
          for loader in client_loaders.values()))


# %% Cell 96
# ============================================================
# CHECKPOINT AND TRAINING HISTORY DIRECTORIES
# ============================================================

CHECKPOINT_DIR = os.path.join(
    PROJECT_DIR, "checkpoints"
)

RESULTS_DIR = os.path.join(
    PROJECT_DIR, "results"
)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# CSV file for validation metrics
HISTORY_PATH = os.path.join(
    RESULTS_DIR,
    "federated_training_history.csv"
)

# Initialize training history
training_history = []

print("CHECKPOINT SYSTEM INITIALIZED")
print("=" * 55)
print("Checkpoint directory:", CHECKPOINT_DIR)
print("Results directory:", RESULTS_DIR)
print("Training history:", HISTORY_PATH)
print("=" * 55)


# %% Cell 97
# ============================================================
# CENTRALIZED EVALUATION + AUTOMATIC CHECKPOINT SAVING
# ============================================================

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


def evaluate_global_model(model, data_loader):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    average_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return average_loss, accuracy


def server_evaluate_fn(server_round, parameters, config):

    # Load aggregated parameters into global model
    set_model_parameters(global_model, parameters)

    # Evaluate on central validation dataset
    val_loss, val_accuracy = evaluate_global_model(
        global_model,
        val_loader
    )

    # Store validation metrics
    metrics = {
        "round": server_round,
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy
    }

    training_history.append(metrics)

    # Save global model checkpoint
    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"global_model_round_{server_round:02d}.pth"
    )

    torch.save(
        {
            "round": server_round,
            "model_state_dict": global_model.state_dict(),
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "class_names": CLASS_NAMES,
            "architecture": "ResNet18"
        },
        checkpoint_path
    )

    # Save updated training history
    pd.DataFrame(training_history).to_csv(
        HISTORY_PATH,
        index=False
    )

    print(
        f"\nRound {server_round} | "
        f"Validation Loss: {val_loss:.4f} | "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

    print("Checkpoint saved:", checkpoint_path)

    return val_loss, {
        "accuracy": val_accuracy
    }


print("Centralized evaluation and checkpoint saving configured.")
print("Validation images:", len(val_dataset))
print("Checkpoint directory:", CHECKPOINT_DIR)
print("History file:", HISTORY_PATH)


# %% Cell 98
# ============================================================
# FLOWER FEDERATED CLIENT IMPLEMENTATION
# ============================================================

class BrainTumorFlowerClient(fl.client.NumPyClient):

    def __init__(self, client_id, train_loader):

        self.client_id = client_id
        self.train_loader = train_loader

        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            len(CLASS_NAMES)
        )

        self.model = self.model.to(DEVICE)

        self.criterion = nn.CrossEntropyLoss()

    def get_parameters(self, config):
        return get_model_parameters(self.model)

    def fit(self, parameters, config):

        set_model_parameters(self.model, parameters)

        self.model.train()

        optimizer = optim.SGD(
            self.model.parameters(),
            lr=LEARNING_RATE,
            momentum=MOMENTUM
        )

        epochs = config.get("local_epochs", LOCAL_EPOCHS)

        for epoch in range(epochs):

            running_loss = 0.0
            total_samples = 0

            for images, labels in self.train_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                running_loss += loss.item() * labels.size(0)
                total_samples += labels.size(0)

        average_loss = running_loss / total_samples

        print(
            f"Client {self.client_id} | "
            f"Training Loss: {average_loss:.4f}"
        )

        return (
            get_model_parameters(self.model),
            len(self.train_loader.dataset),
            {"train_loss": float(average_loss)}
        )

    def evaluate(self, parameters, config):

        set_model_parameters(self.model, parameters)

        return (
            0.0,
            len(self.train_loader.dataset),
            {}
        )


print("Flower client class created successfully.")


# %% Cell 99
# ============================================================
# FLOWER CLIENT APPLICATION
# ============================================================

def client_fn(context: fl.common.Context):

    client_id = int(context.node_config["partition-id"])

    train_loader = client_loaders[client_id]

    client = BrainTumorFlowerClient(
        client_id=client_id,
        train_loader=train_loader
    )

    return client.to_client()


client_app = fl.client.ClientApp(
    client_fn=client_fn
)

print("Flower ClientApp created successfully.")
print("Available clients:", len(client_loaders))


# %% Cell 100
# ============================================================
# FEDAVG STRATEGY — 10 COMMUNICATION ROUNDS
# ============================================================

def full_fit_config(server_round):
    return {
        "local_epochs": LOCAL_EPOCHS
    }


strategy = fl.server.strategy.FedAvg(
    fraction_fit=FRACTION_FIT,
    fraction_evaluate=FRACTION_EVALUATE,
    min_fit_clients=MIN_FIT_CLIENTS,
    min_evaluate_clients=0,
    min_available_clients=MIN_AVAILABLE_CLIENTS,
    initial_parameters=fl.common.ndarrays_to_parameters(
        initial_parameters
    ),
    on_fit_config_fn=full_fit_config,
    evaluate_fn=server_evaluate_fn
)

print("FedAvg strategy configured successfully.")
print("Communication rounds:", NUM_ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)
print("Participating clients:", NUM_CLIENTS)
print("Aggregation: FedAvg")


# %% Cell 101
# ============================================================
# FLOWER SERVER APPLICATION
# ============================================================

def full_server_fn(context: fl.common.Context):

    return fl.server.ServerAppComponents(
        strategy=strategy,
        config=fl.server.ServerConfig(
            num_rounds=NUM_ROUNDS
        )
    )


server_app = fl.server.ServerApp(
    server_fn=full_server_fn
)

print("Flower ServerApp created successfully.")
print("Communication rounds:", NUM_ROUNDS)
print("Checkpoint saving: Enabled")
print("Validation evaluation: Enabled")


# %% Cell 102
# ============================================================
# FINAL FEDERATED LEARNING READINESS CHECK
# ============================================================

checks = {
    "GPU available": torch.cuda.is_available(),
    "Original model parameters available": len(initial_parameters) == 122,
    "10 client DataLoaders available": len(client_loaders) == NUM_CLIENTS,
    "All client DataLoaders valid": all(
        isinstance(loader, DataLoader)
        for loader in client_loaders.values()
    ),
    "All training images assigned": sum(
        len(loader.dataset)
        for loader in client_loaders.values()
    ) == len(train_dataset),
    "Flower ClientApp available": client_app is not None,
    "Flower ServerApp available": server_app is not None,
    "Checkpoint callback available": callable(server_evaluate_fn),
    "Checkpoint directory exists": os.path.exists(CHECKPOINT_DIR),
    "Validation dataset available": len(val_dataset) == 1424,
    "Test dataset reserved": len(test_dataset) == 1420
}

print("=" * 60)
print("FINAL TRAINING READINESS AUDIT")
print("=" * 60)

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print("=" * 60)

print("All checks passed:", all(checks.values()))
print("Communication rounds:", NUM_ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)
print("Clients:", NUM_CLIENTS)
print("=" * 60)


# %% Cell 103
# ============================================================
# RAY SIMULATION BACKEND CONFIGURATION
# ============================================================

CLIENT_RESOURCES = {
    "num_cpus": 2,
    "num_gpus": 1.0
}

BACKEND_CONFIG = {
    "client_resources": CLIENT_RESOURCES,
    "init_args": {
        "include_dashboard": False,
        "ignore_reinit_error": True
    }
}

print("RAY BACKEND CONFIGURED")
print("=" * 50)
print("Client CPU allocation:", CLIENT_RESOURCES["num_cpus"])
print("Client GPU allocation:", CLIENT_RESOURCES["num_gpus"])
print("Dashboard:", BACKEND_CONFIG["init_args"]["include_dashboard"])
print("Backend:", "Ray")
print("=" * 50)


# %% Cell 104
# ============================================================
# FULL FEDERATED LEARNING TRAINING
# ResNet18 + Flower + FedAvg
# 10 COMMUNICATION ROUNDS
# ============================================================

print("=" * 65)
print("STARTING FEDERATED LEARNING EXPERIMENT")
print("=" * 65)

print("Clients:", NUM_CLIENTS)
print("Communication rounds:", NUM_ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Device:", DEVICE)

print("\nCheckpoint saving: ENABLED")
print("Validation monitoring: ENABLED")
print("\nTraining started...\n")

fl.simulation.run_simulation(
    server_app=server_app,
    client_app=client_app,
    num_supernodes=NUM_CLIENTS,
    backend_name="ray",
    backend_config=BACKEND_CONFIG,
    verbose_logging=True
)

print("\n" + "=" * 65)
print("FEDERATED LEARNING EXPERIMENT COMPLETED")
print("=" * 65)
