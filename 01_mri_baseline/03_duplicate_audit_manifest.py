# Extracted from Brain_Tumor_FL (1).ipynb, zero-based cells 17–27.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 17
# ============================================
# 15. CROSS-DATASET DUPLICATE AUDIT
# ============================================

import hashlib
from pathlib import Path
from collections import defaultdict

def calculate_image_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


dataset_roots = {
    "SARTAJ": SARTAJ_DIR,
    "Figshare": MAT_DATA_DIR,
    "Br35H_yes": os.path.join(BR35H_DIR, "yes"),
    "Br35H_no": os.path.join(BR35H_DIR, "no")
}

hash_records = defaultdict(list)

for dataset_name, root_dir in dataset_roots.items():

    if dataset_name == "Figshare":
        continue  # MATLAB files require separate image-level extraction

    for file_path in Path(root_dir).rglob("*"):

        if file_path.is_file() and file_path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp"
        }:

            image_hash = calculate_image_hash(file_path)

            hash_records[image_hash].append(
                (dataset_name, str(file_path))
            )


duplicate_groups = {
    image_hash: records
    for image_hash, records in hash_records.items()
    if len(records) > 1
}

print("IMAGE HASH AUDIT")
print("=" * 60)

print("Total images checked:", sum(len(v) for v in hash_records.values()))
print("Unique image hashes:", len(hash_records))
print("Duplicate image groups:", len(duplicate_groups))

print("\nSample duplicate groups:")

for records in list(duplicate_groups.values())[:10]:
    for dataset_name, path in records:
        print(dataset_name, "->", path)
    print("-" * 40)


# %% Cell 18
# ============================================
# 16. DUPLICATE GROUP ANALYSIS
# ============================================

from collections import Counter

print("DUPLICATE DISTRIBUTION ANALYSIS")
print("=" * 65)

duplicate_location_counts = Counter()
cross_class_groups = []
cross_split_groups = []
cross_dataset_groups = []

for image_hash, records in duplicate_groups.items():

    locations = []

    for dataset_name, path in records:

        parts = Path(path).parts

        if dataset_name == "SARTAJ":
            split = parts[-3]
            class_name = parts[-2]
        else:
            split = "N/A"
            class_name = dataset_name

        locations.append({
            "dataset": dataset_name,
            "split": split,
            "class": class_name
        })

    datasets = {x["dataset"] for x in locations}
    classes = {(x["dataset"], x["class"]) for x in locations}
    splits = {(x["dataset"], x["split"]) for x in locations}

    if len(classes) > 1:
        cross_class_groups.append(records)

    if len(splits) > 1:
        cross_split_groups.append(records)

    if len(datasets) > 1:
        cross_dataset_groups.append(records)

    for dataset in datasets:
        duplicate_location_counts[dataset] += 1

print("Duplicate groups by dataset:")
for dataset, count in duplicate_location_counts.items():
    print(f"{dataset}: {count}")

print("\nCross-class duplicate groups:", len(cross_class_groups))
print("Cross-split duplicate groups:", len(cross_split_groups))
print("Cross-dataset duplicate groups:", len(cross_dataset_groups))

print("\nSample cross-split duplicates:")

for records in cross_split_groups[:5]:
    for dataset_name, path in records:
        print(dataset_name, "->", path)
    print("-" * 40)

print("\nSample cross-class duplicates:")

for records in cross_class_groups[:5]:
    for dataset_name, path in records:
        print(dataset_name, "->", path)
    print("-" * 40)


# %% Cell 19
# ============================================
# 17. CORRECTED DUPLICATE CLASSIFICATION AUDIT
# ============================================

from pathlib import Path
from collections import Counter

def get_image_metadata(dataset_name, path):

    parts = Path(path).parts

    if dataset_name == "SARTAJ":
        split = parts[-3]
        class_name = parts[-2]

        label_mapping = {
            "glioma_tumor": "glioma",
            "meningioma_tumor": "meningioma",
            "no_tumor": "no_tumor",
            "pituitary_tumor": "pituitary"
        }

        return split, label_mapping.get(class_name, "unknown")

    elif dataset_name == "Br35H_no":
        return None, "no_tumor"

    elif dataset_name == "Br35H_yes":
        return None, "tumor_unknown"

    return None, "unknown"


cross_dataset_groups = []
true_cross_class_groups = []
sartaj_train_test_leakage = []
br35h_binary_overlap = []

for image_hash, records in duplicate_groups.items():

    metadata = [
        {
            "dataset": dataset,
            "path": path,
            "split": get_image_metadata(dataset, path)[0],
            "label": get_image_metadata(dataset, path)[1]
        }
        for dataset, path in records
    ]

    datasets = {x["dataset"] for x in metadata}
    known_labels = {
        x["label"] for x in metadata
        if x["label"] != "tumor_unknown"
    }

    if len(datasets) > 1:
        cross_dataset_groups.append(metadata)

    if len(known_labels) > 1:
        true_cross_class_groups.append(metadata)

    sartaj_splits = {
        x["split"] for x in metadata
        if x["dataset"] == "SARTAJ"
    }

    if {"Training", "Testing"}.issubset(sartaj_splits):
        sartaj_train_test_leakage.append(metadata)

    if {"Br35H_no", "Br35H_yes"}.issubset(datasets):
        br35h_binary_overlap.append(metadata)


print("=" * 65)
print("CORRECTED DUPLICATE AUDIT")
print("=" * 65)

print("Cross-dataset duplicate groups:",
      len(cross_dataset_groups))

print("Confirmed conflicting known labels:",
      len(true_cross_class_groups))

print("SARTAJ Training-Testing leakage groups:",
      len(sartaj_train_test_leakage))

print("Br35H yes-no overlap groups:",
      len(br35h_binary_overlap))


print("\nCROSS-DATASET DUPLICATE EXAMPLES")

for group in cross_dataset_groups[:5]:
    for item in group:
        print(
            item["dataset"],
            "|", item["label"],
            "|", item["path"]
        )
    print("-" * 50)


# %% Cell 20
# ============================================
# 18. FIGSHARE PATIENT AND CLASS AUDIT
# ============================================

import h5py
import numpy as np
import os
from collections import Counter, defaultdict
from pathlib import Path

figshare_records = []
class_counts = Counter()
patient_class_counts = defaultdict(set)

mat_files = sorted(Path(MAT_DATA_DIR).glob("*.mat"))

for mat_path in mat_files:

    with h5py.File(mat_path, "r") as f:

        cjdata = f["cjdata"]

        label = int(np.array(cjdata["label"])[0, 0])

        # Decode patient ID stored as ASCII character codes
        pid_array = np.array(cjdata["PID"]).flatten()
        patient_id = "".join(
            chr(int(x)) for x in pid_array
        )

        record = {
            "file": str(mat_path),
            "label": label,
            "patient_id": patient_id,
            "image_shape": tuple(cjdata["image"].shape)
        }

        figshare_records.append(record)

        class_counts[label] += 1
        patient_class_counts[patient_id].add(label)


label_mapping = {
    1: "Meningioma",
    2: "Glioma",
    3: "Pituitary"
}

print("=" * 60)
print("FIGSHARE DATASET AUDIT")
print("=" * 60)

print("Total MATLAB image files:", len(figshare_records))
print("Unique patients:", len(patient_class_counts))

print("\nClass distribution:")

for label, name in label_mapping.items():
    print(f"{name}: {class_counts[label]}")

print("\nPatient ID sample:")
for record in figshare_records[:5]:
    print(
        record["patient_id"],
        "|",
        label_mapping[record["label"]],
        "|",
        record["image_shape"]
    )

print(
    "\nPatients associated with multiple tumor classes:",
    sum(len(labels) > 1 for labels in patient_class_counts.values())
)


# %% Cell 21
# ============================================
# 19. FIGSHARE IMAGE INTEGRITY AUDIT
# ============================================

import h5py
import numpy as np
from pathlib import Path
from collections import Counter

valid_images = 0
invalid_images = []
image_shapes = Counter()
image_dtypes = Counter()
intensity_ranges = []

for mat_path in Path(MAT_DATA_DIR).glob("*.mat"):

    try:
        with h5py.File(mat_path, "r") as f:

            image = np.array(f["cjdata"]["image"])

            if (
                image.ndim != 2
                or image.size == 0
                or not np.isfinite(image).all()
                or np.min(image) == np.max(image)
            ):
                invalid_images.append(mat_path.name)
                continue

            valid_images += 1
            image_shapes[image.shape] += 1
            image_dtypes[str(image.dtype)] += 1

            intensity_ranges.append(
                (float(image.min()), float(image.max()))
            )

    except Exception as error:
        invalid_images.append(mat_path.name)

print("=" * 60)
print("FIGSHARE IMAGE INTEGRITY REPORT")
print("=" * 60)

print("Total files:", len(list(Path(MAT_DATA_DIR).glob("*.mat"))))
print("Valid images:", valid_images)
print("Invalid images:", len(invalid_images))

print("\nImage dimensions:", dict(image_shapes))
print("Image data types:", dict(image_dtypes))

if intensity_ranges:
    print("\nMinimum pixel intensity:",
          min(x[0] for x in intensity_ranges))

    print("Maximum pixel intensity:",
          max(x[1] for x in intensity_ranges))

if invalid_images:
    print("\nInvalid file samples:", invalid_images[:10])


# %% Cell 22
# ============================================
# 20. FIGSHARE IMAGE STATISTICS
# ============================================

import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sample_files = [
    "1.mat",
    "100.mat",
    "1000.mat",
    "2000.mat",
    "3000.mat"
]

fig, axes = plt.subplots(1, 5, figsize=(18, 4))

for ax, filename in zip(axes, sample_files):

    file_path = Path(MAT_DATA_DIR) / filename

    with h5py.File(file_path, "r") as f:
        image = np.array(f["cjdata"]["image"])
        label = int(np.array(f["cjdata"]["label"])[0, 0])

    ax.imshow(image, cmap="gray")
    ax.set_title(
        f"{filename}\n{label_mapping[label]}"
    )
    ax.axis("off")

plt.suptitle("Figshare MRI Sample Images")
plt.tight_layout()
plt.show()


# %% Cell 23
# ============================================
# 21. CROSS-DATASET DECODED IMAGE HASH AUDIT
# ============================================

import os
import h5py
import hashlib
import numpy as np

from pathlib import Path
from PIL import Image
from collections import defaultdict

# Store decoded image hashes
decoded_hash_records = defaultdict(list)


# --------------------------------------------
# 1. Process JPEG/PNG datasets
# --------------------------------------------

image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

image_sources = {
    "SARTAJ": SARTAJ_DIR,
    "Br35H_no": os.path.join(BR35H_DIR, "no"),
    "Br35H_yes": os.path.join(BR35H_DIR, "yes")
}

def calculate_decoded_hash(image_array):

    image_array = np.ascontiguousarray(image_array)

    hasher = hashlib.sha256()

    hasher.update(str(image_array.shape).encode())
    hasher.update(image_array.tobytes())

    return hasher.hexdigest()


for dataset_name, root_dir in image_sources.items():

    image_paths = [
        p for p in Path(root_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in image_extensions
    ]

    for image_path in image_paths:

        try:
            with Image.open(image_path) as img:
                image_array = np.array(img.convert("L"))

            image_hash = calculate_decoded_hash(image_array)

            decoded_hash_records[image_hash].append({
                "dataset": dataset_name,
                "path": str(image_path)
            })

        except Exception as error:
            print("Image read error:", image_path, error)


# --------------------------------------------
# 2. Process Figshare MATLAB images
# --------------------------------------------

for mat_path in Path(MAT_DATA_DIR).glob("*.mat"):

    try:
        with h5py.File(mat_path, "r") as f:

            image = np.array(f["cjdata"]["image"])

            # Convert image to uint8 for comparison
            image = image.astype(np.float32)

            min_val = image.min()
            max_val = image.max()

            if max_val > min_val:

                image = (
                    (image - min_val) /
                    (max_val - min_val) * 255
                ).astype(np.uint8)

            else:
                image = np.zeros(image.shape, dtype=np.uint8)

            image_hash = calculate_decoded_hash(image)

            decoded_hash_records[image_hash].append({
                "dataset": "Figshare",
                "path": str(mat_path)
            })

    except Exception as error:
        print("MATLAB read error:", mat_path.name, error)


# --------------------------------------------
# 3. Identify exact decoded-image duplicates
# --------------------------------------------

decoded_duplicate_groups = {
    image_hash: records
    for image_hash, records in decoded_hash_records.items()
    if len(records) > 1
}

cross_source_duplicates = {
    image_hash: records
    for image_hash, records in decoded_duplicate_groups.items()
    if len({record["dataset"] for record in records}) > 1
}


# --------------------------------------------
# 4. Display results
# --------------------------------------------

print("=" * 65)
print("DECODED IMAGE HASH AUDIT")
print("=" * 65)

print("Total decoded images:", sum(
    len(records) for records in decoded_hash_records.values()
))

print("Unique decoded image hashes:",
      len(decoded_hash_records))

print("Total duplicate groups:",
      len(decoded_duplicate_groups))

print("Cross-source duplicate groups:",
      len(cross_source_duplicates))


print("\nDUPLICATE GROUPS BY DATASET")

dataset_duplicate_counts = defaultdict(int)

for records in decoded_duplicate_groups.values():

    for record in records:
        dataset_duplicate_counts[record["dataset"]] += 1

for dataset, count in dataset_duplicate_counts.items():
    print(f"{dataset}: {count}")


print("\nSAMPLE CROSS-SOURCE DUPLICATES")

for records in list(cross_source_duplicates.values())[:10]:

    for record in records:
        print(record["dataset"], "->", record["path"])

    print("-" * 50)


# %% Cell 24
# ============================================
# 22. DUPLICATE SOURCE COMBINATION ANALYSIS
# ============================================

from collections import Counter
from pathlib import Path

source_pair_counts = Counter()
duplicate_class_counts = Counter()

def get_class_from_path(dataset, path):

    parts = Path(path).parts

    if dataset == "SARTAJ":
        return parts[-2]

    if dataset == "Br35H_no":
        return "no_tumor"

    if dataset == "Br35H_yes":
        return "tumor_unknown"

    if dataset == "Figshare":
        return "figshare"

    return "unknown"


for image_hash, records in decoded_duplicate_groups.items():

    sources = sorted(set(r["dataset"] for r in records))

    if len(sources) > 1:

        source_pair_counts[tuple(sources)] += 1

    classes = sorted(set(
        get_class_from_path(r["dataset"], r["path"])
        for r in records
    ))

    duplicate_class_counts[tuple(classes)] += 1


print("=" * 65)
print("DUPLICATE SOURCE COMBINATIONS")
print("=" * 65)

for pair, count in source_pair_counts.most_common():
    print(f"{' + '.join(pair)}: {count} groups")


print("\nDUPLICATE CLASS COMBINATIONS")
print("=" * 65)

for classes, count in duplicate_class_counts.most_common():
    print(f"{' + '.join(classes)}: {count} groups")


print("\nFIGSHARE DUPLICATE GROUPS")
figshare_groups = [
    records for records in decoded_duplicate_groups.values()
    if any(r["dataset"] == "Figshare" for r in records)
]

print("Groups containing Figshare images:", len(figshare_groups))


print("\nSAMPLE SARTAJ - BR35H NO-TUMOR MATCHES")

count = 0

for records in cross_source_duplicates.values():

    sources = {r["dataset"] for r in records}

    if {"SARTAJ", "Br35H_no"}.issubset(sources):

        for record in records:
            print(record["dataset"], "->", record["path"])

        print("-" * 50)

        count += 1

        if count == 5:
            break


# %% Cell 25
# ============================================
# 23. UNIFIED DATASET MANIFEST
# ============================================

import pandas as pd
import numpy as np
import h5py
from pathlib import Path
from PIL import Image
import hashlib
import os

CLASS_MAPPING = {
    "glioma_tumor": "glioma",
    "meningioma_tumor": "meningioma",
    "pituitary_tumor": "pituitary",
    "no_tumor": "no_tumor"
}

records = []

def get_image_hash(image_array):
    image_array = np.ascontiguousarray(image_array)

    hasher = hashlib.sha256()
    hasher.update(str(image_array.shape).encode())
    hasher.update(image_array.tobytes())

    return hasher.hexdigest()


# --------------------------------------------
# 1. SARTAJ
# --------------------------------------------

for image_path in Path(SARTAJ_DIR).rglob("*"):

    if image_path.suffix.lower() not in {
        ".jpg", ".jpeg", ".png", ".bmp"
    }:
        continue

    class_folder = image_path.parent.name

    if class_folder not in CLASS_MAPPING:
        continue

    with Image.open(image_path) as img:
        image_array = np.array(img.convert("L"))

    records.append({
        "image_path": str(image_path),
        "source": "SARTAJ",
        "label": CLASS_MAPPING[class_folder],
        "patient_id": None,
        "image_hash": get_image_hash(image_array),
        "original_split": image_path.parent.parent.name
    })


# --------------------------------------------
# 2. FIGSHARE
# --------------------------------------------

FIGSHARE_LABELS = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary"
}

for mat_path in Path(MAT_DATA_DIR).glob("*.mat"):

    with h5py.File(mat_path, "r") as f:

        cjdata = f["cjdata"]

        image = np.array(cjdata["image"])
        label = int(np.array(cjdata["label"])[0, 0])

        pid_array = np.array(cjdata["PID"]).flatten()
        patient_id = "".join(chr(int(x)) for x in pid_array)

        image_float = image.astype(np.float32)

        min_val = image_float.min()
        max_val = image_float.max()

        if max_val > min_val:
            image_uint8 = (
                (image_float - min_val) /
                (max_val - min_val) * 255
            ).astype(np.uint8)
        else:
            image_uint8 = np.zeros(
                image.shape, dtype=np.uint8
            )

        records.append({
            "image_path": str(mat_path),
            "source": "Figshare",
            "label": FIGSHARE_LABELS[label],
            "patient_id": patient_id,
            "image_hash": get_image_hash(image_uint8),
            "original_split": "unspecified"
        })


# --------------------------------------------
# 3. BR35H NO-TUMOR IMAGES
# --------------------------------------------

BR35H_NO_DIR = os.path.join(BR35H_DIR, "no")

for image_path in Path(BR35H_NO_DIR).glob("*"):

    if image_path.suffix.lower() not in {
        ".jpg", ".jpeg", ".png", ".bmp"
    }:
        continue

    with Image.open(image_path) as img:
        image_array = np.array(img.convert("L"))

    records.append({
        "image_path": str(image_path),
        "source": "Br35H",
        "label": "no_tumor",
        "patient_id": None,
        "image_hash": get_image_hash(image_array),
        "original_split": "unspecified"
    })


# --------------------------------------------
# 4. CREATE MANIFEST
# --------------------------------------------

dataset_manifest = pd.DataFrame(records)

dataset_manifest["duplicate_group"] = (
    dataset_manifest.groupby("image_hash").ngroup()
)

dataset_manifest["is_duplicate"] = (
    dataset_manifest.duplicated(
        subset="image_hash", keep=False
    )
)

print("=" * 65)
print("UNIFIED DATASET MANIFEST")
print("=" * 65)

print("Total eligible records:", len(dataset_manifest))
print("Unique image hashes:",
      dataset_manifest["image_hash"].nunique())

print("\nSource distribution:")
print(dataset_manifest["source"].value_counts())

print("\nClass distribution:")
print(dataset_manifest["label"].value_counts())

print("\nDuplicate records:",
      dataset_manifest["is_duplicate"].sum())

print("\nSample manifest:")
display(dataset_manifest.head(10))


# %% Cell 26
# ============================================
# 24. DUPLICATE VALIDATION AND DEDUPLICATION
# ============================================

import pandas as pd

# Source retention priority
source_priority = {
    "SARTAJ": 1,
    "Figshare": 2,
    "Br35H": 3
}

# Check for conflicting labels within identical hashes
label_counts = (
    dataset_manifest.groupby("image_hash")["label"].nunique()
)

conflicting_hashes = label_counts[label_counts > 1]

print("=" * 65)
print("DUPLICATE LABEL VALIDATION")
print("=" * 65)

print("Conflicting image hashes:", len(conflicting_hashes))

if len(conflicting_hashes) > 0:

    print("\nConflicting records:")
    display(
        dataset_manifest[
            dataset_manifest["image_hash"].isin(
                conflicting_hashes.index
            )
        ].sort_values("image_hash")
    )

    raise ValueError(
        "Conflicting labels detected. Resolve them before deduplication."
    )

else:

    print("No conflicting labels detected.")

    # Apply deterministic source priority
    sorted_manifest = dataset_manifest.copy()

    sorted_manifest["source_priority"] = (
        sorted_manifest["source"].map(source_priority)
    )

    sorted_manifest = sorted_manifest.sort_values(
        ["source_priority", "image_path"]
    )

    # Keep one record per exact decoded image hash
    deduplicated_manifest = (
        sorted_manifest
        .drop_duplicates(subset="image_hash", keep="first")
        .drop(columns="source_priority")
        .reset_index(drop=True)
    )

    print("\nDEDUPLICATION SUMMARY")
    print("=" * 65)

    print("Original records:", len(dataset_manifest))
    print("Retained unique records:", len(deduplicated_manifest))
    print("Removed duplicate records:",
          len(dataset_manifest) - len(deduplicated_manifest))

    print("\nFinal source distribution:")
    print(deduplicated_manifest["source"].value_counts())

    print("\nFinal class distribution:")
    print(deduplicated_manifest["label"].value_counts())

    print("\nRemaining duplicate hashes:",
          deduplicated_manifest["image_hash"].duplicated().sum())


# %% Cell 27
# ============================================
# 25. SAVE DEDUPLICATED DATASET MANIFEST
# ============================================

MANIFEST_DIR = os.path.join(PROJECT_DIR, "manifests")

os.makedirs(MANIFEST_DIR, exist_ok=True)

MANIFEST_PATH = os.path.join(
    MANIFEST_DIR,
    "deduplicated_dataset_manifest.csv"
)

deduplicated_manifest.to_csv(
    MANIFEST_PATH,
    index=False
)

print("Manifest saved successfully!")
print("Location:", MANIFEST_PATH)
print("Total records:", len(deduplicated_manifest))
print("File size:",
      round(os.path.getsize(MANIFEST_PATH) / 1024, 2), "KB")
