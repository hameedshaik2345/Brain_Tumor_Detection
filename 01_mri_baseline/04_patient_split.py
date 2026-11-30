# Extracted from Brain_Tumor_FL (1).ipynb, zero-based cells 28–31.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 28
from sklearn.model_selection import StratifiedGroupKFold

# Create a group identifier for every image.
# Figshare images are grouped by patient.
# Other datasets use individual image hashes as groups.

deduplicated_manifest["group_id"] = deduplicated_manifest.apply(
    lambda row: (
        f"figshare_{row['patient_id']}"
        if row["source"] == "Figshare" and pd.notna(row["patient_id"])
        else f"image_{row['image_hash']}"
    ),
    axis=1
)

print("GROUP PREPARATION AUDIT")
print("=" * 50)

print("Total images:", len(deduplicated_manifest))
print("Unique groups:", deduplicated_manifest["group_id"].nunique())

figshare_groups = deduplicated_manifest[
    deduplicated_manifest["source"] == "Figshare"
]["group_id"].nunique()

print("Unique Figshare patient groups:", figshare_groups)

print("\nClass distribution:")
print(deduplicated_manifest["label"].value_counts())

print("\nGroup preparation completed.")


# %% Cell 29
# Create patient-aware, stratified dataset splits

sgkf = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

fold_assignments = {}

for fold, (_, val_indices) in enumerate(
    sgkf.split(
        X=deduplicated_manifest,
        y=deduplicated_manifest["label"],
        groups=deduplicated_manifest["group_id"]
    )
):
    fold_assignments.update({
        idx: fold for idx in val_indices
    })

deduplicated_manifest["fold"] = (
    deduplicated_manifest.index.map(fold_assignments)
)

deduplicated_manifest["split"] = (
    deduplicated_manifest["fold"].map({
        0: "test",
        1: "validation",
        2: "train",
        3: "train",
        4: "train"
    })
)

# Display split sizes
print("DATASET SPLIT SUMMARY")
print("=" * 50)

print(deduplicated_manifest["split"].value_counts())

print("\nCLASS DISTRIBUTION BY SPLIT")
print("=" * 50)

print(
    pd.crosstab(
        deduplicated_manifest["split"],
        deduplicated_manifest["label"]
    )
)


# %% Cell 30
# Verify that no patient/image group crosses dataset splits

group_split_counts = (
    deduplicated_manifest
    .groupby("group_id")["split"]
    .nunique()
)

cross_split_groups = group_split_counts[group_split_counts > 1]

print("DATA LEAKAGE VERIFICATION")
print("=" * 50)

print("Groups appearing in multiple splits:", len(cross_split_groups))
print(
    "Unassigned records:",
    deduplicated_manifest["split"].isna().sum()
)

print("\nSplit-wise unique group counts:")
print(
    deduplicated_manifest.groupby("split")["group_id"].nunique()
)

assert len(cross_split_groups) == 0, "Data leakage detected!"
assert deduplicated_manifest["split"].isna().sum() == 0, "Unassigned records found!"

print("\nSUCCESS: No group overlap detected between splits.")


# %% Cell 31
# Save the final patient-aware dataset manifest

SPLIT_MANIFEST_PATH = os.path.join(
    MANIFEST_DIR,
    "brain_tumor_patient_aware_split_manifest.csv"
)

deduplicated_manifest.to_csv(
    SPLIT_MANIFEST_PATH,
    index=False
)

print("FINAL SPLIT MANIFEST SAVED")
print("=" * 50)
print("Location:", SPLIT_MANIFEST_PATH)
print("Total records:", len(deduplicated_manifest))
print("Training:", (deduplicated_manifest["split"] == "train").sum())
print("Validation:", (deduplicated_manifest["split"] == "validation").sum())
print("Testing:", (deduplicated_manifest["split"] == "test").sum())
print("File size:", round(os.path.getsize(SPLIT_MANIFEST_PATH) / 1024, 2), "KB")
