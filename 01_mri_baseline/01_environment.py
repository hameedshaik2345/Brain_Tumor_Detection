# Extracted from Brain_Tumor_FL (1).ipynb, zero-based cells 0–7.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 0
# ============================================
# 1. ENVIRONMENT VERIFICATION
# ============================================

import torch
import platform

print("Python Version:", platform.python_version())
print("PyTorch Version:", torch.__version__)

if torch.cuda.is_available():
    print("GPU Available:", torch.cuda.get_device_name(0))
    print("CUDA Version:", torch.version.cuda)
else:
    print("GPU Not Available")
    print("Please enable GPU in Runtime Settings.")


# %% Cell 1
# COLAB COMMAND: %pip install -q "flwr[simulation]" torch torchvision scikit-learn pandas matplotlib seaborn opencv-python


# %% Cell 2
import flwr
import torch
import torchvision
import sklearn
import cv2

print("Flower Version:", flwr.__version__)
print("PyTorch Version:", torch.__version__)
print("Torchvision Version:", torchvision.__version__)
print("Scikit-learn Version:", sklearn.__version__)
print("OpenCV Version:", cv2.__version__)
print("GPU:", torch.cuda.get_device_name(0))


# %% Cell 3
# ============================================
# 3. GOOGLE DRIVE CONFIGURATION
# ============================================

from google.colab import drive
import os

# Mount Google Drive
drive.mount('/content/drive')

# Create project directory
PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

# Dataset directories
DATASET_DIR = os.path.join(PROJECT_DIR, "datasets")
SARTAJ_DIR = os.path.join(DATASET_DIR, "SARTAJ")
FIGSHARE_DIR = os.path.join(DATASET_DIR, "Figshare")
BR35H_DIR = os.path.join(DATASET_DIR, "Br35H")

# Output directories
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "checkpoints")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

# Create directories
for directory in [
    SARTAJ_DIR,
    FIGSHARE_DIR,
    BR35H_DIR,
    MODEL_DIR,
    CHECKPOINT_DIR,
    RESULTS_DIR
]:
    os.makedirs(directory, exist_ok=True)

print("Google Drive connected successfully!")
print("\nProject directory:", PROJECT_DIR)

print("\nDirectory structure created:")
for directory in [
    DATASET_DIR, SARTAJ_DIR, FIGSHARE_DIR, BR35H_DIR,
    MODEL_DIR, CHECKPOINT_DIR, RESULTS_DIR
]:
    print("✔", directory)


# %% Cell 4
# ============================================
# 4. DATASET DIRECTORY INSPECTION
# ============================================

import os

dataset_paths = {
    "SARTAJ": SARTAJ_DIR,
    "Figshare": FIGSHARE_DIR,
    "Br35H": BR35H_DIR
}

for dataset_name, dataset_path in dataset_paths.items():

    print("\n" + "=" * 50)
    print(f"{dataset_name} DATASET")
    print("=" * 50)

    if not os.path.exists(dataset_path):
        print("Directory not found!")
        continue

    contents = os.listdir(dataset_path)

    if not contents:
        print("Directory is empty. Dataset needs to be uploaded.")
    else:
        for item in contents:
            item_path = os.path.join(dataset_path, item)

            if os.path.isdir(item_path):
                print(f"[FOLDER] {item}")
            else:
                print(f"[FILE]   {item}")


# %% Cell 5
# COLAB COMMAND: %pip install -q --upgrade kaggle


# %% Cell 6
import os
from getpass import getpass

os.makedirs("/root/.kaggle", exist_ok=True)

token = getpass("Enter your NEW Kaggle API token: ")

token_path = "/root/.kaggle/access_token"

with open(token_path, "w") as f:
    f.write(token.strip())

os.chmod(token_path, 0o600)

del token

print("Kaggle token configured securely!")


# %% Cell 7
# COLAB COMMAND: !kaggle datasets list -s "brain tumor" --page-size 5
