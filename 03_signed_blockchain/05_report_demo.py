# Extracted from Healthcare_Project_Continuation_ipynb.ipynb, zero-based cells 17–19.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 17

# ============================================================
# STEP 16: CONSOLIDATED PROJECT RESULTS REPORT
# ============================================================

import os
import json
import pandas as pd
from datetime import datetime, timezone

EXP_DIR = os.path.join(
    PROJECT_DIR, "secure_updates", "secure_fl_experiment"
)

RESULTS_DIR = os.path.join(EXP_DIR, "results")
TEST_DIR = os.path.join(EXP_DIR, "audit_logs")

AUDIT_DIR = os.path.join(
    PROJECT_DIR, "secure_updates", "blockchain_audit"
)

history_path = os.path.join(
    RESULTS_DIR, "secure_federated_training_history.csv"
)

test_path = os.path.join(
    TEST_DIR, "round13_final_test_evaluation.json"
)

security_path = os.path.join(
    AUDIT_DIR, "blockchain_security_audit_report.json"
)

output_path = os.path.join(
    AUDIT_DIR, "final_project_results_report.json"
)

# Load existing verified evidence
history = pd.read_csv(history_path)

with open(test_path) as f:
    test_results = json.load(f)

with open(security_path) as f:
    security_results = json.load(f)

# Verify blockchain again using the saved module
verification = blockchain_verifier.verify_files(
    LEDGER_PATH, REGISTRY_PATH
)

assert all(r["status"] == "VALID" for r in verification)

# Preserve the original test metrics rather than inventing
# new values or recalculating them from rounded displays.
report = {
    "project": (
        "Secure and Privacy-Preserving Federated Learning "
        "and Blockchain Framework for Brain Tumor Detection"
    ),
    "generated_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "federated_learning": {
        "architecture": "ResNet18",
        "aggregation": "Flower FedAvg",
        "hospital_clients": 10,
        "completed_rounds": 13,
        "secure_rounds": [11, 12, 13],
        "validation_history": history.to_dict(
            orient="records"
        )
    },
    "final_test_evaluation": test_results,
    "blockchain": {
        "total_blocks": len(verification),
        "historical_simulated_blocks": [0, 1, 2, 3, 4],
        "cryptographically_signed_blocks": [5],
        "verified_block_5_signatures": (
            verification[5]["valid_signatures"]
        ),
        "required_quorum": 3,
        "all_blocks_valid": True,
        "advanced_attack_tests": (
            security_results["security_tests"]
        ),
        "all_advanced_attacks_rejected": (
            security_results["all_attack_tests_rejected"]
        )
    },
    "implementation_limitations": [
        "The four validators run in a local simulation, "
        "not an independent distributed network.",
        "Historical blocks 0-4 contain simulated approvals.",
        "Individual historical ciphertext hashes "
        "were not retained.",
        "AES-GCM protects model updates in transit; "
        "the central server decrypts before FedAvg.",
        "The reported MRI accuracy is held-out test "
        "performance, not clinical validation."
    ]
}

# Avoid overwriting a previous report.
if os.path.exists(output_path):
    raise FileExistsError(
        "The consolidated report already exists. "
        "Existing evidence has not been overwritten."
    )

with open(output_path, "x") as f:
    json.dump(report, f, indent=2)

print("=" * 65)
print("FINAL PROJECT RESULTS REPORT")
print("=" * 65)

print("FL clients:", report["federated_learning"]["hospital_clients"])
print("Secure rounds:", report["federated_learning"]["secure_rounds"])

print("\nValidation history:")
print(history.to_string(index=False))

print("\nFinal test evaluation fields:")
for key, value in test_results.items():
    if isinstance(value, (int, float, str, bool)):
        print(f"{key}: {value}")

print("\nBlockchain blocks:", report["blockchain"]["total_blocks"])
print("Verified signatures:", report["blockchain"]["verified_block_5_signatures"])
print("Blockchain valid:", report["blockchain"]["all_blocks_valid"])
print("Attacks rejected:", report["blockchain"]["all_advanced_attacks_rejected"])

print("\nReport saved:")
print(output_path)

print("\nSTEP 16: SUCCESS")


# %% Cell 18

# ============================================================
# STEP 18: PROJECT DEMONSTRATION SUMMARY
# NO MODEL TRAINING, NO PRIVATE KEYS REQUIRED
# ============================================================

import os
import json
import pandas as pd
import sys

PROJECT = PROJECT_DIR

EXPERIMENT = os.path.join(
    PROJECT, "secure_updates", "secure_fl_experiment"
)

AUDIT = os.path.join(
    PROJECT, "secure_updates", "blockchain_audit"
)

history_path = os.path.join(
    EXPERIMENT,
    "results",
    "secure_federated_training_history.csv"
)

test_path = os.path.join(
    EXPERIMENT,
    "audit_logs",
    "round13_final_test_evaluation.json"
)

ledger_path = os.path.join(
    AUDIT,
    "healthcare_fl_blockchain.json"
)

registry_path = os.path.join(
    AUDIT,
    "validator_public_registry.json"
)

security_path = os.path.join(
    AUDIT,
    "blockchain_security_audit_report.json"
)

# Load saved evidence
history = pd.read_csv(history_path)

with open(test_path) as f:
    evaluation = json.load(f)

with open(security_path) as f:
    security = json.load(f)

# Load permanent blockchain verifier
if AUDIT not in sys.path:
    sys.path.insert(0, AUDIT)

import blockchain_verifier

verification = blockchain_verifier.verify_files(
    ledger_path,
    registry_path
)

assert all(
    result["status"] == "VALID"
    for result in verification
)

# ----------------------------------------------
# DISPLAY DEMONSTRATION SUMMARY
# ----------------------------------------------

print("=" * 70)
print("SECURE FEDERATED BRAIN TUMOR DETECTION")
print("PROJECT DEMONSTRATION")
print("=" * 70)

print("\n1. FEDERATED LEARNING")
print("Model: ResNet18")
print("Clients: 10 simulated hospitals")
print("Aggregation: Flower FedAvg")
print("Completed FL rounds: 13")

print("\nSecure training history:")
print(history.to_string(index=False))

print("\n2. FINAL BRAIN TUMOR CLASSIFICATION RESULTS")
print("Test images:", evaluation["test_images"])
print(
    "Test accuracy:",
    f'{evaluation["test_accuracy"] * 100:.4f}%'
)
print(
    "Weighted F1:",
    f'{evaluation["weighted_f1_score"]:.4f}'
)

print("\n3. BLOCKCHAIN AUDIT")
print("Total blocks:", len(verification))

for item in verification:
    print(
        f'Block {item["block"]}: '
        f'{item["status"]} | '
        f'{item["consensus"]} | '
        f'Signatures: {item["valid_signatures"]}'
    )

print("\n4. SECURITY ATTACK TESTS")

for test in security["security_tests"]:
    print(
        test["test"],
        "=> REJECTED" if not test["accepted"]
        else "=> ACCEPTED"
    )

assert all(
    not test["accepted"]
    for test in security["security_tests"]
)

print("\n" + "=" * 70)
print("PROJECT DEMONSTRATION: SUCCESS")
print("All blockchain blocks verified")
print("No GPU or model retraining required")
print("=" * 70)


# %% Cell 19

# ============================================================
# STEP 19A: CREATE STANDALONE PROJECT DEMONSTRATION NOTEBOOK
# NO TRAINING, NO GPU, NO PRIVATE KEYS
# ============================================================

import os
import nbformat as nbf

DEMO_PATH = os.path.join(
    PROJECT_DIR,
    "Healthcare_Project_Final_Demo.ipynb"
)

if os.path.exists(DEMO_PATH):
    raise FileExistsError(
        "Demo notebook already exists. "
        "It will not be overwritten."
    )

nb = nbf.v4.new_notebook()

nb["cells"] = [

    nbf.v4.new_markdown_cell("""
# Secure Federated Brain Tumor Detection

## Final Project Demonstration

**Implemented components**
- ResNet18 federated learning with 10 simulated hospitals
- Post-quantum secure model-update communication
- Blockchain audit and Falcon-512 signed validator quorum
- Security verification and saved experimental results

This demonstration loads existing results. It does not retrain models.
"""),

    nbf.v4.new_code_cell("""
from google.colab import drive
drive.mount("/content/drive")

import os
import sys
import subprocess
import importlib.util
import json
import pandas as pd

# Locate the project in My Drive, including one parent folder.
base = "/content/drive/MyDrive"
PROJECT_DIR = None

for root, dirs, files in os.walk(base):
    depth = os.path.relpath(root, base).count(os.sep)
    if os.path.basename(root) == "Multimodal_Healthcare_FL":
        PROJECT_DIR = root
        break
    if depth >= 2:
        dirs[:] = []

assert PROJECT_DIR, "Project folder not found"

AUDIT_DIR = os.path.join(
    PROJECT_DIR, "secure_updates", "blockchain_audit"
)

EXP_DIR = os.path.join(
    PROJECT_DIR, "secure_updates", "secure_fl_experiment"
)

print("Project found:", PROJECT_DIR)
"""),

    nbf.v4.new_code_cell("""
# Install a compatible Falcon-512 implementation if needed.
try:
    from pqcrypto.sign import falcon_512
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "-q", "--force-reinstall", "pqcrypto==0.3.3"
    ])
    for name in list(sys.modules):
        if name == "pqcrypto" or name.startswith("pqcrypto."):
            del sys.modules[name]
    from pqcrypto.sign import falcon_512

if AUDIT_DIR not in sys.path:
    sys.path.insert(0, AUDIT_DIR)

import blockchain_verifier

print("Falcon-512 and verifier available")
"""),

    nbf.v4.new_code_cell("""
history = pd.read_csv(os.path.join(
    EXP_DIR, "results",
    "secure_federated_training_history.csv"
))

with open(os.path.join(
    EXP_DIR, "audit_logs",
    "round13_final_test_evaluation.json"
)) as f:
    evaluation = json.load(f)

print("FEDERATED LEARNING RESULTS")
print("Clients: 10")
print("Model: ResNet18")
print("Completed rounds: 13")
print()
print(history.to_string(index=False))
print()
print(
    "Held-out test accuracy:",
    f'{evaluation["test_accuracy"] * 100:.4f}%'
)
print("Test images:", evaluation["test_images"])
print("Weighted F1:", round(
    evaluation["weighted_f1_score"], 4
))
"""),

    nbf.v4.new_code_cell("""
results = blockchain_verifier.verify_files(
    os.path.join(
        AUDIT_DIR, "healthcare_fl_blockchain.json"
    ),
    os.path.join(
        AUDIT_DIR, "validator_public_registry.json"
    )
)

print("BLOCKCHAIN VERIFICATION")

for item in results:
    print(
        f'Block {item["block"]}: {item["status"]} | '
        f'{item["consensus"]} | '
        f'Signatures: {item["valid_signatures"]}'
    )

assert all(item["status"] == "VALID" for item in results)
assert results[5]["valid_signatures"] == 3

print("\\nAll six blocks verified successfully")
"""),

    nbf.v4.new_code_cell("""
with open(os.path.join(
    AUDIT_DIR, "blockchain_security_audit_report.json"
)) as f:
    audit = json.load(f)

print("RECORDED ADVANCED SECURITY TEST RESULTS")

for test in audit["security_tests"]:
    print(
        test["test"],
        "REJECTED" if not test["accepted"] else "ACCEPTED"
    )

assert audit["all_attack_tests_rejected"]

print("\\nFINAL PROJECT DEMONSTRATION: PASSED")
print("No model retraining performed")
"""),

    nbf.v4.new_markdown_cell("""
## Implementation scope

Blocks 0–4 contain historical simulated validator approvals.
Block 5 contains three cryptographically verified Falcon-512
signatures in a local Colab simulation.

The system is not an independent distributed BFT network.
AES-GCM secures model-update transport; the aggregation server
decrypts updates before FedAvg. ZKP and CKKS aggregation are
not implemented.

Reported model accuracy is held-out dataset performance,
not clinical diagnostic validation.
""")
]

nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    }
}

with open(DEMO_PATH, "x", encoding="utf-8") as f:
    nbf.write(nb, f)

print("=" * 65)
print("STANDALONE DEMONSTRATION NOTEBOOK CREATED")
print("=" * 65)
print("File:", DEMO_PATH)
print("Cells:", len(nb["cells"]))
print("Training required: NO")
print("Private vault password required: NO")
print("\nSTEP 19A: SUCCESS")
