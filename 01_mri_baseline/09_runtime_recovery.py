# Extracted from Brain_Tumor_FL (1).ipynb, zero-based cells 105–119.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 105
from google.colab import drive
drive.mount('/content/drive')


# %% Cell 106
import os

PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"
CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "checkpoints")

print("Project directory exists:", os.path.exists(PROJECT_DIR))
print("Checkpoint directory exists:", os.path.exists(CHECKPOINT_DIR))

if os.path.exists(CHECKPOINT_DIR):
    print("\nFiles inside checkpoint directory:")
    print(os.listdir(CHECKPOINT_DIR))


# %% Cell 107
import os
import pandas as pd

HISTORY_PATH = (
    "/content/drive/MyDrive/Multimodal_Healthcare_FL/"
    "results/federated_training_history.csv"
)

if os.path.exists(HISTORY_PATH):
    history_df = pd.read_csv(HISTORY_PATH)

    print("FEDERATED TRAINING HISTORY")
    print("=" * 65)
    display(history_df)

    print("\nBest validation accuracy:")
    print(history_df.loc[history_df["validation_accuracy"].idxmax()])
else:
    print("Training history CSV not found.")


# %% Cell 108
import torch
import os

checkpoint_path = os.path.join(
    CHECKPOINT_DIR,
    "global_model_round_07.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

print("Checkpoint verification")
print("=" * 50)
print("Round:", checkpoint["round"])
print("Validation loss:", checkpoint["validation_loss"])
print("Validation accuracy:", checkpoint["validation_accuracy"])
print("Architecture:", checkpoint["architecture"])
print("Model parameters:", len(checkpoint["model_state_dict"]))


# %% Cell 109
import torch

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Selected device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# %% Cell 110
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

INDEX_TO_CLASS = {
    index: name
    for index, name in enumerate(CLASS_NAMES)
}

print("Class configuration restored:")
for index, name in enumerate(CLASS_NAMES):
    print(f"{index}: {name}")


# %% Cell 111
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

print("Model parameter functions restored successfully!")


# %% Cell 112
import torch
import os
from torchvision import models
import torch.nn as nn

CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "global_model_round_07.pth"
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

global_model = models.resnet18(weights=None)
global_model.fc = nn.Linear(
    global_model.fc.in_features,
    len(CLASS_NAMES)
)

global_model.load_state_dict(checkpoint["model_state_dict"])
global_model = global_model.to(DEVICE)

resumed_parameters = get_model_parameters(global_model)

print("Round 7 model restored successfully!")
print("Starting validation accuracy:",
      checkpoint["validation_accuracy"])
print("Next communication round: 8")


# %% Cell 113
import os
import pandas as pd

PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

MANIFEST_PATH = os.path.join(
    PROJECT_DIR,
    "manifests",
    "brain_tumor_patient_aware_split_manifest.csv"
)

df = pd.read_csv(MANIFEST_PATH)

print("Dataset manifest loaded successfully!")
print("Total images:", len(df))
print("\nSplit distribution:")
print(df["split"].value_counts())

print("\nClass distribution:")
print(df.groupby(["split", "label"]).size().unstack(fill_value=0))


# %% Cell 114
import numpy as np
import h5py
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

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

print("Image preprocessing restored successfully!")


# %% Cell 115
class BrainTumorDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]

        image = load_brain_image(row["image_path"])
        label = CLASS_TO_INDEX[row["label"]]

        if self.transform:
            image = self.transform(image)

        return image, label


train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()
test_df = df[df["split"] == "test"].copy()

train_dataset = BrainTumorDataset(train_df, image_transform)
val_dataset = BrainTumorDataset(val_df, image_transform)
test_dataset = BrainTumorDataset(test_df, image_transform)

print("PyTorch datasets rebuilt successfully!")
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images:", len(test_dataset))


# %% Cell 116
from sklearn.model_selection import StratifiedGroupKFold

NUM_CLIENTS = 10

client_splitter = StratifiedGroupKFold(
    n_splits=NUM_CLIENTS,
    shuffle=True,
    random_state=42
)

client_loaders = {}

for client_id, (_, client_indices) in enumerate(
    client_splitter.split(
        train_df,
        train_df["label"],
        groups=train_df["group_id"]
    )
):
    client_df = train_df.iloc[client_indices].copy()

    client_dataset = BrainTumorDataset(
        client_df,
        image_transform
    )

    client_loaders[client_id] = DataLoader(
        client_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

print("FEDERATED CLIENT PARTITIONS RESTORED")
print("=" * 55)

total_images = 0

for client_id, loader in client_loaders.items():
    count = len(loader.dataset)
    total_images += count
    print(f"Client {client_id}: {count} images")

print("-" * 55)
print("Total client images:", total_images)
print("Expected training images:", len(train_dataset))
print("Partition integrity:", total_images == len(train_dataset))


# %% Cell 117
val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print("Validation DataLoader restored!")
print("Validation images:", len(val_loader.dataset))
print("Validation batches:", len(val_loader))


# %% Cell 118
NUM_CLIENTS = 10
NUM_ROUNDS = 3
LOCAL_EPOCHS = 30
BATCH_SIZE = 32

LEARNING_RATE = 0.01
MOMENTUM = 0.9

FRACTION_FIT = 1.0
FRACTION_EVALUATE = 0.0

MIN_FIT_CLIENTS = 10
MIN_AVAILABLE_CLIENTS = 10

print("RESUMED TRAINING CONFIGURATION")
print("=" * 45)
print("Starting from: Round 7")
print("Next round: 8")
print("Final round: 10")
print("Additional rounds:", NUM_ROUNDS)
print("Clients:", NUM_CLIENTS)
print("Local epochs:", LOCAL_EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Device:", DEVICE)


# %% Cell 119
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
else:
    DEVICE = torch.device("cpu")
    print("GPU is not currently available.")
