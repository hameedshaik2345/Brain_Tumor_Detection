# Extracted from Healthcare_Project_Continuation_ipynb.ipynb, zero-based cells 20–23.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 20

# ============================================================
# STEP 20A: FEDERATED LEARNING ACCURACY GRAPH
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "secure_fl_experiment",
    "results"
)

FIGURES_DIR = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "blockchain_audit",
    "project_figures"
)

os.makedirs(FIGURES_DIR, exist_ok=True)

history_path = os.path.join(
    RESULTS_DIR,
    "secure_federated_training_history.csv"
)

history = pd.read_csv(history_path).sort_values("round")

rounds = history["round"].astype(int)
accuracy = history["validation_accuracy"] * 100

plt.figure(figsize=(9, 5))

plt.plot(
    rounds,
    accuracy,
    marker="o",
    linewidth=2,
    markersize=8
)

for round_num, acc in zip(rounds, accuracy):
    plt.annotate(
        f"{acc:.2f}%",
        (round_num, acc),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center"
    )

plt.title("Secure Federated Learning Validation Accuracy")
plt.xlabel("Federated Learning Round")
plt.ylabel("Validation Accuracy (%)")
plt.xticks(rounds)
plt.ylim(
    max(0, accuracy.min() - 1),
    min(100, accuracy.max() + 1)
)
plt.grid(True, alpha=0.3)
plt.tight_layout()

output_path = os.path.join(
    FIGURES_DIR,
    "secure_fl_validation_accuracy.png"
)

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("=" * 60)
print("FEDERATED LEARNING ACCURACY GRAPH SAVED")
print("=" * 60)
print("Rounds:", list(rounds))
print("Validation accuracies:", [
    f"{a:.4f}%" for a in accuracy
])
print("Saved to:", output_path)
print("\nSTEP 20A: SUCCESS")


# %% Cell 21

# ============================================================
# STEP 20B: GENERATE BRAIN TUMOR CONFUSION MATRIX
# USE SAVED TEST RESULTS — NO RETRAINING
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

AUDIT_LOGS = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "secure_fl_experiment",
    "audit_logs"
)

FIGURES_DIR = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "blockchain_audit",
    "project_figures"
)

os.makedirs(FIGURES_DIR, exist_ok=True)

matrix_path = os.path.join(
    AUDIT_LOGS,
    "round13_confusion_matrix.csv"
)

# Read the saved confusion matrix.
df = pd.read_csv(matrix_path, index_col=0)

print("Loaded confusion matrix:")
print(df)

# Validate before plotting.
cm = df.to_numpy()

assert cm.shape == (4, 4), (
    f"Expected a 4x4 matrix, got {cm.shape}"
)
assert np.issubdtype(cm.dtype, np.number)
assert np.all(cm >= 0)
assert int(cm.sum()) == 1420, (
    "Confusion matrix total does not match test set"
)

labels = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

fig, ax = plt.subplots(figsize=(8, 6))

image = ax.imshow(cm, cmap="Blues")
fig.colorbar(image, ax=ax)

ax.set_xticks(range(4))
ax.set_yticks(range(4))
ax.set_xticklabels(labels, rotation=30, ha="right")
ax.set_yticklabels(labels)

for i in range(4):
    for j in range(4):
        ax.text(
            j, i, str(int(cm[i, j])),
            ha="center",
            va="center",
            color="white" if cm[i, j] > cm.max()/2 else "black"
        )

ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")
ax.set_title("Final ResNet18 Brain Tumor Confusion Matrix")

plt.tight_layout()

output_path = os.path.join(
    FIGURES_DIR,
    "round13_confusion_matrix.png"
)

plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)

print("\nTotal test images:", int(cm.sum()))
print("Correct predictions:", int(np.trace(cm)))
print(
    "Test accuracy:",
    f"{np.trace(cm) / cm.sum() * 100:.4f}%"
)
print("\nConfusion matrix saved to:")
print(output_path)

print("\nSTEP 20B: SUCCESS")


# %% Cell 22

# ============================================================
# STEP 20C: BLOCKCHAIN SECURITY RESULTS GRAPH - FIXED
# ============================================================

import os
import json
import matplotlib.pyplot as plt

BLOCKCHAIN_DIR = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "blockchain_audit"
)

FIGURES_DIR = os.path.join(
    BLOCKCHAIN_DIR,
    "project_figures"
)

os.makedirs(FIGURES_DIR, exist_ok=True)

report_path = os.path.join(
    BLOCKCHAIN_DIR,
    "blockchain_security_audit_report.json"
)

# Load saved report
with open(report_path, "r") as f:
    report = json.load(f)

# Use the actual keys in your JSON report
total_blocks = report["total_blocks"]
signed_blocks = len(report["falcon512_signed_blocks"])
verified_signatures = report["block_5_verified_signatures"]
advanced_attacks_tested = len(report["security_tests"])

all_attacks_rejected = report["all_attack_tests_rejected"]
blockchain_valid = report["blockchain_integrity_valid"]

assert blockchain_valid
assert all_attacks_rejected

categories = [
    "Total Blocks",
    "Signed Blocks",
    "Verified Signatures",
    "Advanced Attacks"
]

values = [
    total_blocks,
    signed_blocks,
    verified_signatures,
    advanced_attacks_tested
]

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(categories, values)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.1,
        str(value),
        ha="center",
        va="bottom"
    )

ax.set_title("Blockchain Security Audit Summary")
ax.set_ylabel("Count")
ax.set_ylim(0, max(values) + 1.5)

plt.tight_layout()

output_path = os.path.join(
    FIGURES_DIR,
    "blockchain_security_summary.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

print("=" * 60)
print("BLOCKCHAIN SECURITY GRAPH SAVED")
print("=" * 60)

print("Total blocks:", total_blocks)
print("Signed blocks:", signed_blocks)
print("Verified Falcon-512 signatures:", verified_signatures)
print("Advanced attacks tested:", advanced_attacks_tested)
print("Blockchain valid:", blockchain_valid)
print("All attacks rejected:", all_attacks_rejected)

print("\nSaved graph:", output_path)
print("\nSTEP 20C: SUCCESS")


# %% Cell 23
from pathlib import Path

code_file = (
    Path(PROJECT_DIR)
    / "secure_updates"
    / "secure_communication_v2.py"
)

print(code_file.read_text())
