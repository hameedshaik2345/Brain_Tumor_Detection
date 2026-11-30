# Extracted from FL_Training_Final (3).ipynb, zero-based cells 136–139.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 136

# ============================================================
# STEP 2: PERMISSIONED HEALTHCARE BLOCKCHAIN AUDIT FOUNDATION
# ============================================================

import os
import json
import time
import hashlib
from datetime import datetime, timezone

# Persistent blockchain directory
BLOCKCHAIN_DIR = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "blockchain_audit"
)

os.makedirs(BLOCKCHAIN_DIR, exist_ok=True)

BLOCKCHAIN_PATH = os.path.join(
    BLOCKCHAIN_DIR,
    "healthcare_fl_blockchain.json"
)

# Four simulated permissioned validators
VALIDATORS = [
    "validator_0",
    "validator_1",
    "validator_2",
    "validator_3"
]

# BFT-style prototype quorum
TOTAL_VALIDATORS = len(VALIDATORS)
REQUIRED_APPROVALS = 3

assert REQUIRED_APPROVALS > (2 * TOTAL_VALIDATORS) / 3

# ------------------------------------------------------------
# HASH UTILITIES
# ------------------------------------------------------------

def calculate_sha256(data):

    if isinstance(data, str):
        data = data.encode("utf-8")

    return hashlib.sha256(data).hexdigest()


def canonical_json(data):

    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":")
    )


# ------------------------------------------------------------
# MERKLE ROOT
# ------------------------------------------------------------

def calculate_merkle_root(transaction_hashes):

    if not transaction_hashes:
        return calculate_sha256("EMPTY_BLOCK")

    hashes = list(transaction_hashes)

    while len(hashes) > 1:

        if len(hashes) % 2 == 1:
            hashes.append(hashes[-1])

        next_level = []

        for i in range(0, len(hashes), 2):

            combined = hashes[i] + hashes[i + 1]

            next_level.append(
                calculate_sha256(combined)
            )

        hashes = next_level

    return hashes[0]


# ------------------------------------------------------------
# GENESIS BLOCK
# ------------------------------------------------------------

def create_genesis_block():

    block = {
        "index": 0,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "previous_hash": "0" * 64,
        "transactions": [],
        "merkle_root": calculate_merkle_root([]),
        "validator_approvals": VALIDATORS,
        "consensus": "GENESIS",
    }

    block["block_hash"] = calculate_sha256(
        canonical_json(block)
    )

    return block


# ------------------------------------------------------------
# BLOCKCHAIN CLASS
# ------------------------------------------------------------

class HealthcareBlockchain:

    def __init__(self, storage_path):

        self.storage_path = storage_path

        if os.path.exists(storage_path):

            with open(storage_path, "r") as f:
                self.chain = json.load(f)

        else:

            self.chain = [
                create_genesis_block()
            ]

            self.save()

    def save(self):

        temporary_path = self.storage_path + ".tmp"

        with open(temporary_path, "w") as f:

            json.dump(
                self.chain,
                f,
                indent=4
            )

            f.flush()
            os.fsync(f.fileno())

        os.replace(
            temporary_path,
            self.storage_path
        )

    def latest_block(self):

        return self.chain[-1]

    def add_block(self, transactions):

        previous = self.latest_block()

        transaction_hashes = [
            calculate_sha256(canonical_json(tx))
            for tx in transactions
        ]

        merkle_root = calculate_merkle_root(
            transaction_hashes
        )

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        # Simulated validator approval record.
        approvals = list(VALIDATORS)

        if len(approvals) < REQUIRED_APPROVALS:
            raise RuntimeError(
                "Validator quorum not achieved"
            )

        block = {
            "index": previous["index"] + 1,
            "timestamp": timestamp,
            "previous_hash": previous["block_hash"],
            "transactions": transactions,
            "merkle_root": merkle_root,
            "validator_approvals": approvals,
            "consensus": "SIMULATED_BFT_QUORUM"
        }

        block["block_hash"] = calculate_sha256(
            canonical_json(block)
        )

        self.chain.append(block)

        self.save()

        return block

    def verify_chain(self):

        for i, block in enumerate(self.chain):

            stored_hash = block["block_hash"]

            block_data = {
                key: value
                for key, value in block.items()
                if key != "block_hash"
            }

            calculated_hash = calculate_sha256(
                canonical_json(block_data)
            )

            if stored_hash != calculated_hash:
                return False

            if i > 0:

                previous = self.chain[i - 1]

                if block["previous_hash"] != previous["block_hash"]:
                    return False

                transaction_hashes = [
                    calculate_sha256(canonical_json(tx))
                    for tx in block["transactions"]
                ]

                expected_merkle = calculate_merkle_root(
                    transaction_hashes
                )

                if block["merkle_root"] != expected_merkle:
                    return False

                if len(block["validator_approvals"]) < REQUIRED_APPROVALS:
                    return False

        return True


# ------------------------------------------------------------
# INITIALIZE BLOCKCHAIN
# ------------------------------------------------------------

healthcare_chain = HealthcareBlockchain(
    BLOCKCHAIN_PATH
)

print("=" * 65)
print("HEALTHCARE BLOCKCHAIN FOUNDATION INITIALIZED")
print("=" * 65)

print("Validators:", TOTAL_VALIDATORS)
print("Required quorum:", REQUIRED_APPROVALS)
print("Consensus mode: Simulated BFT quorum")
print("Hash algorithm: SHA-256")
print("Merkle tree: Enabled")
print("Persistent storage:", BLOCKCHAIN_PATH)
print("Existing blocks:", len(healthcare_chain.chain))
print("Blockchain integrity:", healthcare_chain.verify_chain())

assert healthcare_chain.verify_chain()

print("\nBLOCKCHAIN FOUNDATION: SUCCESS")


# %% Cell 137

# ============================================================
# STEP 3: INSPECT FEDERATED LEARNING AUDIT EVIDENCE
# ============================================================

import os
import json
import sqlite3
import hashlib
import pandas as pd

PROJECT_DIR = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

EXPERIMENT_DIR = os.path.join(
    PROJECT_DIR, "secure_updates", "secure_fl_experiment"
)

CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "checkpoints")
RESULTS_DIR = os.path.join(EXPERIMENT_DIR, "results")
AUDIT_DIR = os.path.join(EXPERIMENT_DIR, "audit_logs")

REPLAY_DB = os.path.join(
    AUDIT_DIR, "flower_replay_protection.db"
)

# Locate replay database if it is stored elsewhere
if not os.path.exists(REPLAY_DB):
    candidate = os.path.join(
        PROJECT_DIR,
        "secure_updates",
        "secure_fl_experiment",
        "flower_replay_protection.db"
    )
    if os.path.exists(candidate):
        REPLAY_DB = candidate

print("=" * 65)
print("FEDERATED LEARNING AUDIT EVIDENCE")
print("=" * 65)

# 1. Audit files
print("\n1. EXISTING AUDIT FILES")

for folder in [AUDIT_DIR, RESULTS_DIR]:
    print(f"\n{folder}")
    if os.path.exists(folder):
        for filename in sorted(os.listdir(folder)):
            print(" -", filename)
    else:
        print(" Folder not found")

# 2. Training history
print("\n2. SECURE TRAINING HISTORY")

history_path = os.path.join(
    RESULTS_DIR,
    "secure_federated_training_history.csv"
)

if os.path.exists(history_path):
    history = pd.read_csv(history_path)
    print(history.to_string(index=False))
else:
    history = None
    print("Training history CSV not found")

# 3. Checkpoint hashes
print("\n3. GLOBAL MODEL CHECKPOINT HASHES")

checkpoint_hashes = {}

for round_number in [11, 12, 13]:

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"secure_global_model_round_{round_number}.pth"
    )

    if not os.path.exists(checkpoint_path):
        print(f"Round {round_number}: checkpoint missing")
        continue

    digest = hashlib.sha256()

    with open(checkpoint_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    checkpoint_hashes[round_number] = digest.hexdigest()

    print(
        f"Round {round_number}: "
        f"{checkpoint_hashes[round_number]}"
    )

# 4. Replay database inspection
print("\n4. REPLAY-PROTECTION DATABASE")

if os.path.exists(REPLAY_DB):

    print("Database:", REPLAY_DB)

    connection = sqlite3.connect(REPLAY_DB)
    cursor = connection.cursor()

    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )

    tables = [
        row[0] for row in cursor.fetchall()
    ]

    print("Tables:", tables)

    for table in tables:

        print(f"\nTable: {table}")

        cursor.execute(
            f'PRAGMA table_info("{table}")'
        )

        columns = [
            row[1] for row in cursor.fetchall()
        ]

        print("Columns:", columns)

        cursor.execute(
            f'SELECT COUNT(*) FROM "{table}"'
        )

        print("Record count:", cursor.fetchone()[0])

        cursor.execute(
            f'SELECT * FROM "{table}" LIMIT 15'
        )

        rows = cursor.fetchall()

        for row in rows:
            print(row)

    connection.close()

else:
    print("Replay database not found at expected path.")

print("\n" + "=" * 65)
print("EVIDENCE INSPECTION COMPLETED")
print("=" * 65)


# %% Cell 138

# ============================================================
# STEP 4: ADD VERIFIED EXPERIMENT RECORDS TO THE BLOCKCHAIN
# ============================================================

import json
import os
from datetime import datetime, timezone

# Evidence files
history_path = os.path.join(
    RESULTS_DIR,
    "secure_federated_training_history.csv"
)

evaluation_path = os.path.join(
    AUDIT_DIR,
    "round13_final_test_evaluation.json"
)

assert os.path.exists(history_path), "Training history missing"
assert os.path.exists(evaluation_path), "Final evaluation missing"

history = pd.read_csv(history_path)

with open(evaluation_path, "r") as f:
    final_evaluation = json.load(f)

# Verified hospital identities from successful Flower aggregation logs.
# Sorted here for consistent audit representation, not arrival order.
HOSPITALS = [
    f"hospital_{i}" for i in range(10)
]

# Checkpoint hashes calculated in the previous inspection cell.
assert set(checkpoint_hashes.keys()) >= {11, 12, 13}

# Find existing transaction IDs to avoid duplicate records.
existing_transaction_ids = {
    tx["transaction_id"]
    for block in healthcare_chain.chain
    for tx in block.get("transactions", [])
}

new_transactions = []

# ------------------------------------------------------------
# 1. HISTORICAL SECURE FEDERATED TRAINING ROUNDS
# ------------------------------------------------------------

for round_number in [11, 12, 13]:

    row = history.loc[
        history["round"] == round_number
    ]

    assert len(row) == 1, (
        f"Expected exactly one history record for Round {round_number}"
    )

    row = row.iloc[0]

    transaction = {
        "transaction_id": f"secure_fl_round_{round_number:02d}",
        "transaction_type": "FEDERATED_ROUND_AUDIT",
        "experiment": "Multimodal Healthcare Intelligence",
        "round": int(round_number),

        "model": "ResNet18",
        "aggregation": "FedAvg",

        "participating_hospitals": HOSPITALS,
        "authenticated_hospital_count": 10,
        "updates_received": 10,
        "aggregation_failures": 0,

        "signature_verification": (
            "All 10 hospital updates authenticated by the "
            "secure aggregation layer, according to Flower logs"
        ),

        "update_hash": None,
        "update_hash_status": (
            "Individual encrypted update hashes were not retained "
            "for historical blockchain recording"
        ),

        "validation_loss": float(row["validation_loss"]),
        "validation_accuracy": float(row["validation_accuracy"]),
        "validation_images": int(row["validation_images"]),

        "global_model_checkpoint": (
            f"secure_global_model_round_{round_number}.pth"
        ),
        "global_model_sha256": checkpoint_hashes[round_number],

        "evidence_source": [
            "Secure federated training history CSV",
            "Flower secure aggregation execution logs",
            "Saved global model checkpoint"
        ],

        "recorded_at_utc": datetime.now(
            timezone.utc
        ).isoformat()
    }

    new_transactions.append(transaction)


# ------------------------------------------------------------
# 2. FINAL HELD-OUT TEST EVALUATION
# ------------------------------------------------------------

test_transaction = {
    "transaction_id": "final_test_evaluation_round_13",
    "transaction_type": "FINAL_MODEL_EVALUATION",

    "model": "ResNet18",
    "federated_round": 13,

    "evaluation_type": "Held-out test set",

    "test_images": int(final_evaluation["test_images"]),
    "test_accuracy": float(final_evaluation["test_accuracy"]),
    "weighted_precision": float(
        final_evaluation["weighted_precision"]
    ),
    "weighted_recall": float(
        final_evaluation["weighted_recall"]
    ),
    "weighted_f1_score": float(
        final_evaluation["weighted_f1_score"]
    ),

    "global_model_sha256": checkpoint_hashes[13],

    "evaluation_artifact": "round13_final_test_evaluation.json",

    "evidence_source": [
        "Final test evaluation JSON",
        "Round 13 global model checkpoint"
    ],

    "recorded_at_utc": datetime.now(
        timezone.utc
    ).isoformat()
}

new_transactions.append(test_transaction)


# ------------------------------------------------------------
# 3. COMMIT TRANSACTIONS WITHOUT DUPLICATES
# ------------------------------------------------------------

for transaction in new_transactions:

    tx_id = transaction["transaction_id"]

    if tx_id in existing_transaction_ids:
        print("Already recorded:", tx_id)
        continue

    block = healthcare_chain.add_block([transaction])

    existing_transaction_ids.add(tx_id)

    print(
        f"Committed {tx_id} "
        f"-> Block #{block['index']}"
    )


# ------------------------------------------------------------
# 4. VERIFY BLOCKCHAIN
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("BLOCKCHAIN AUDIT RECORDING COMPLETE")
print("=" * 65)

print("Total blocks:", len(healthcare_chain.chain))
print("Blockchain integrity:", healthcare_chain.verify_chain())
print("Blockchain file:", BLOCKCHAIN_PATH)

assert healthcare_chain.verify_chain()

print("\nRecorded transactions:")

for block in healthcare_chain.chain:

    for tx in block.get("transactions", []):

        print(
            f"Block {block['index']}: "
            f"{tx['transaction_id']}"
        )

print("\nBLOCKCHAIN AUDIT: SUCCESS")


# %% Cell 139

# ============================================================
# STEP 5: BLOCKCHAIN TAMPER-DETECTION TEST
# ============================================================

import copy

# Preserve the original blockchain
original_chain = healthcare_chain.chain

# Create a temporary copy
healthcare_chain.chain = copy.deepcopy(original_chain)

# Verify the untouched copy first
original_valid = healthcare_chain.verify_chain()

print("Original chain valid:", original_valid)

# Tamper with the validation accuracy in Round 11
healthcare_chain.chain[1]["transactions"][0][
    "validation_accuracy"
] = 0.9999

# Verify after tampering
tampered_valid = healthcare_chain.verify_chain()

print("Tampered chain valid:", tampered_valid)

# Restore original blockchain in memory
healthcare_chain.chain = original_chain

# Verify restoration
restored_valid = healthcare_chain.verify_chain()

print("Restored chain valid:", restored_valid)

# Confirm persisted blockchain is still valid
with open(BLOCKCHAIN_PATH, "r") as f:
    saved_chain = json.load(f)

print(
    "Saved blockchain blocks:",
    len(saved_chain)
)

print(
    "Saved blockchain unchanged:",
    saved_chain == original_chain
)

assert original_valid is True
assert tampered_valid is False
assert restored_valid is True
assert saved_chain == original_chain

print("\nTAMPER-DETECTION TEST: PASSED")
