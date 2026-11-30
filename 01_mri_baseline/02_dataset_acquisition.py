# Extracted from Brain_Tumor_FL (1).ipynb, zero-based cells 8–16.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 8
# # ============================================
# # 6. DOWNLOAD SARTAJ DATASET
# # ============================================
# 
# !kaggle datasets download \
#     -d sartajbhuvaji/brain-tumor-classification-mri \
#     -p "{SARTAJ_DIR}" \
#     --unzip
# 
# print("\nSARTAJ dataset download completed!")


# %% Cell 9
# ============================================
# 7. VERIFY SARTAJ DATASET
# ============================================

import os

for root, dirs, files in os.walk(SARTAJ_DIR):
    level = root.replace(SARTAJ_DIR, "").count(os.sep)

    if level <= 2:
        print("  " * level + os.path.basename(root) + "/")

        for file in files[:5]:
            print("  " * (level + 1) + file)

print("\nTotal files:", sum(
    len(files) for _, _, files in os.walk(SARTAJ_DIR)
))


# %% Cell 10
# # ============================================
# # 8. DOWNLOAD FIGSHARE DATASET
# # ============================================
# 
# !kaggle datasets download \
#     -d ashkhagan/figshare-brain-tumor-dataset \
#     -p "{FIGSHARE_DIR}" \
#     --unzip
# 
# print("\nFigshare dataset download completed!")


# %% Cell 11
# ============================================
# 9. VERIFY FIGSHARE DATASET
# ============================================

for root, dirs, files in os.walk(FIGSHARE_DIR):
    level = root.replace(FIGSHARE_DIR, "").count(os.sep)

    if level <= 2:
        print("  " * level + os.path.basename(root) + "/")

        for file in files[:5]:
            print("  " * (level + 1) + file)

total_files = sum(
    len(files) for _, _, files in os.walk(FIGSHARE_DIR)
)

print("\nTotal files:", total_files)


# %% Cell 12
# ============================================
# 10. FIGSHARE MATLAB V7.3 FILE INSPECTION
# ============================================

import h5py
import os

sample_file = os.path.join(MAT_DATA_DIR, "1.mat")

print("FIGSHARE MATLAB FILE STRUCTURE")
print("=" * 60)

with h5py.File(sample_file, "r") as f:

    def inspect_structure(name, obj):

        if isinstance(obj, h5py.Dataset):
            print(
                f"Dataset: {name} | "
                f"Shape: {obj.shape} | "
                f"Data Type: {obj.dtype}"
            )

        elif isinstance(obj, h5py.Group):
            print(f"Group: {name}")

    f.visititems(inspect_structure)


# %% Cell 13
# ============================================
# 11. FIGSHARE SAMPLE IMAGE EXTRACTION
# ============================================

import h5py
import numpy as np
import matplotlib.pyplot as plt
import os

sample_file = os.path.join(MAT_DATA_DIR, "1.mat")

with h5py.File(sample_file, "r") as f:

    cjdata = f["cjdata"]

    image = np.array(cjdata["image"])
    label = int(np.array(cjdata["label"])[0, 0])
    patient_id = np.array(cjdata["PID"]).flatten()

    tumor_mask = np.array(cjdata["tumorMask"])

# Label mapping
label_mapping = {
    1: "Meningioma",
    2: "Glioma",
    3: "Pituitary"
}

print("Image shape:", image.shape)
print("Image data type:", image.dtype)
print("Tumor label:", label_mapping[label])
print("Patient ID:", patient_id)

# Visualize MRI image and tumor mask
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(image, cmap="gray")
plt.title("Original MRI Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(tumor_mask, cmap="gray")
plt.title("Tumor Segmentation Mask")
plt.axis("off")

plt.tight_layout()
plt.show()


# %% Cell 14
# # ============================================
# # 12. DOWNLOAD BR35H DATASET
# # ============================================
# 
# !kaggle datasets download \
#     -d ahmedhamada0/brain-tumor-detection \
#     -p "{BR35H_DIR}" \
#     --unzip
# 
# print("\nBr35H dataset download completed!")


# %% Cell 15
# ============================================
# 13. VERIFY BR35H DATASET
# ============================================

for root, dirs, files in os.walk(BR35H_DIR):
    level = root.replace(BR35H_DIR, "").count(os.sep)

    if level <= 3:
        print("  " * level + os.path.basename(root) + "/")

        for file in files[:5]:
            print("  " * (level + 1) + file)

total_files = sum(
    len(files) for _, _, files in os.walk(BR35H_DIR)
)

print("\nTotal files:", total_files)


# %% Cell 16
# ============================================
# 14. BR35H IMAGE COUNT AUDIT
# ============================================

from pathlib import Path

br35h_folders = {
    "Tumor Positive (yes)": os.path.join(BR35H_DIR, "yes"),
    "No Tumor (no)": os.path.join(BR35H_DIR, "no"),
    "Prediction (pred)": os.path.join(BR35H_DIR, "pred"),
    "Mask R-CNN Train": os.path.join(BR35H_DIR, "Br35H-Mask-RCNN", "TRAIN"),
    "Mask R-CNN Test": os.path.join(BR35H_DIR, "Br35H-Mask-RCNN", "TEST"),
    "Mask R-CNN Validation": os.path.join(BR35H_DIR, "Br35H-Mask-RCNN", "VAL")
}

image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

for folder_name, folder_path in br35h_folders.items():

    if os.path.exists(folder_path):

        image_count = sum(
            1 for file in Path(folder_path).iterdir()
            if file.is_file() and file.suffix.lower() in image_extensions
        )

        print(f"{folder_name}: {image_count} images")

    else:
        print(f"{folder_name}: Folder not found")
