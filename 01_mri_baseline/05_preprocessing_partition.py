# Extracted from Brain_Tumor_FL (1).ipynb, zero-based cells 32–38.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 32
from collections import Counter
from PIL import Image
import h5py

print("IMAGE FORMAT AND DIMENSION AUDIT")
print("=" * 60)

print("\nSource distribution:")
print(deduplicated_manifest["source"].value_counts())

print("\nFile extensions:")
print(
    deduplicated_manifest["image_path"]
    .apply(lambda path: os.path.splitext(path)[1].lower())
    .value_counts()
)

print("\nSample image inspection:")
print("-" * 60)

for source in deduplicated_manifest["source"].unique():

    sample = deduplicated_manifest[
        deduplicated_manifest["source"] == source
    ].iloc[0]

    image_path = sample["image_path"]

    print(f"\nSource: {source}")
    print("Path:", image_path)

    if image_path.lower().endswith(".mat"):
        with h5py.File(image_path, "r") as f:
            image = f["cjdata/image"][:]
            print("Image shape:", image.shape)
            print("Data type:", image.dtype)
    else:
        with Image.open(image_path) as img:
            print("Image dimensions:", img.size)
            print("Image mode:", img.mode)
            print("Format:", img.format)


# %% Cell 33
import numpy as np
from PIL import Image
import h5py

print("PIXEL INTENSITY AUDIT")
print("=" * 60)

for source in ["SARTAJ", "Figshare", "Br35H"]:

    sample = deduplicated_manifest[
        deduplicated_manifest["source"] == source
    ].iloc[0]

    image_path = sample["image_path"]

    if image_path.lower().endswith(".mat"):
        with h5py.File(image_path, "r") as f:
            image = np.array(f["cjdata/image"][:])
    else:
        with Image.open(image_path) as img:
            image = np.array(img.convert("RGB"))

    print(f"\nSource: {source}")
    print("Shape:", image.shape)
    print("Data type:", image.dtype)
    print("Minimum intensity:", image.min())
    print("Maximum intensity:", image.max())
    print("Mean intensity:", round(float(image.mean()), 2))
    print("Standard deviation:", round(float(image.std()), 2))


# %% Cell 34
import numpy as np
import h5py
from PIL import Image
import matplotlib.pyplot as plt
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


# ResNet18 input preprocessing
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Test one image from each source
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, source in zip(axes, ["SARTAJ", "Figshare", "Br35H"]):

    sample = deduplicated_manifest[
        deduplicated_manifest["source"] == source
    ].iloc[0]

    image = load_brain_image(sample["image_path"])
    transformed = image_transform(image)

    ax.imshow(image)
    ax.set_title(
        f"{source}\nOriginal: {image.size}\n"
        f"Tensor: {tuple(transformed.shape)}"
    )
    ax.axis("off")

plt.tight_layout()
plt.show()


# %% Cell 35
import torch
from torch.utils.data import Dataset

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

CLASS_TO_INDEX = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}

INDEX_TO_CLASS = {
    index: class_name
    for class_name, index in CLASS_TO_INDEX.items()
}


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


# Create a small dataset for testing
sample_manifest = deduplicated_manifest.sample(
    n=9,
    random_state=42
)

sample_dataset = BrainTumorDataset(
    sample_manifest,
    transform=image_transform
)

print("PYTORCH DATASET VERIFICATION")
print("=" * 50)
print("Dataset size:", len(sample_dataset))

for index in range(3):
    image_tensor, label = sample_dataset[index]

    print(
        f"Sample {index + 1}: "
        f"Image shape = {tuple(image_tensor.shape)}, "
        f"Label = {INDEX_TO_CLASS[label]}"
    )


# %% Cell 36
# Separate the manifest by split

train_df = deduplicated_manifest[
    deduplicated_manifest["split"] == "train"
].copy()

val_df = deduplicated_manifest[
    deduplicated_manifest["split"] == "validation"
].copy()

test_df = deduplicated_manifest[
    deduplicated_manifest["split"] == "test"
].copy()


# Create PyTorch datasets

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


# Verify dataset sizes

print("FINAL PYTORCH DATASET SUMMARY")
print("=" * 50)

print("Training dataset:", len(train_dataset))
print("Validation dataset:", len(val_dataset))
print("Testing dataset:", len(test_dataset))

print("\nTotal images:",
      len(train_dataset) + len(val_dataset) + len(test_dataset))

assert len(train_dataset) == 4469
assert len(val_dataset) == 1424
assert len(test_dataset) == 1420

print("\nAll dataset sizes verified successfully.")


# %% Cell 37
# Create 10 IID-style federated client partitions

NUM_CLIENTS = 10

client_splitter = StratifiedGroupKFold(
    n_splits=NUM_CLIENTS,
    shuffle=True,
    random_state=42
)

client_datasets = {}
client_manifests = {}

for client_id, (_, client_indices) in enumerate(
    client_splitter.split(
        X=train_df,
        y=train_df["label"],
        groups=train_df["group_id"]
    )
):

    client_df = train_df.iloc[client_indices].copy()

    client_manifests[client_id] = client_df

    client_datasets[client_id] = BrainTumorDataset(
        client_df,
        transform=image_transform
    )


# Display client distribution

print("FEDERATED CLIENT DISTRIBUTION")
print("=" * 60)

for client_id, client_df in client_manifests.items():

    print(f"\nClient {client_id}")
    print("Total images:", len(client_df))

    print(
        client_df["label"]
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
        .to_dict()
    )

print("\nTotal client images:",
      sum(len(dataset) for dataset in client_datasets.values()))


# %% Cell 38
# Federated client partition integrity audit

all_client_indices = []

for client_id, client_df in client_manifests.items():
    all_client_indices.extend(client_df.index.tolist())


# Check image coverage and duplication
unique_assigned_indices = set(all_client_indices)
original_train_indices = set(train_df.index)

# Check group overlap between clients
group_owners = {}

for client_id, client_df in client_manifests.items():
    for group_id in client_df["group_id"].unique():
        group_owners.setdefault(group_id, []).append(client_id)

cross_client_groups = {
    group: clients
    for group, clients in group_owners.items()
    if len(clients) > 1
}


# Check missing classes
clients_missing_classes = {}

for client_id, client_df in client_manifests.items():
    missing = set(CLASS_NAMES) - set(client_df["label"].unique())

    if missing:
        clients_missing_classes[client_id] = sorted(missing)


print("FEDERATED PARTITION INTEGRITY AUDIT")
print("=" * 55)

print("Original training images:", len(original_train_indices))
print("Assigned images:", len(all_client_indices))
print("Unique assigned images:", len(unique_assigned_indices))

print("Missing images:",
      len(original_train_indices - unique_assigned_indices))

print("Duplicate assignments:",
      len(all_client_indices) - len(unique_assigned_indices))

print("Groups shared across clients:", len(cross_client_groups))

print("Clients missing classes:", clients_missing_classes)


assert unique_assigned_indices == original_train_indices
assert len(all_client_indices) == len(unique_assigned_indices)
assert len(cross_client_groups) == 0
assert len(clients_missing_classes) == 0

print("\nSUCCESS: All federated partition checks passed.")
