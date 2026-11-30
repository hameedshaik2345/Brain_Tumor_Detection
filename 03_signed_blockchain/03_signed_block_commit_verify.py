# Extracted from Healthcare_Project_Continuation_ipynb.ipynb, zero-based cells 8–11.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 8

# ============================================================
# STEP 9A: INSPECT EXISTING BLOCK HASH FORMAT
# ============================================================

import json
import os
import hashlib

BLOCKCHAIN_PATH = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "blockchain_audit",
    "healthcare_fl_blockchain.json"
)

with open(BLOCKCHAIN_PATH, "r") as f:
    saved_chain = json.load(f)

print("=" * 65)
print("BLOCKCHAIN FORMAT INSPECTION")
print("=" * 65)

print("Total existing blocks:", len(saved_chain))

# Examine the latest committed block.
last_block = saved_chain[-1]

print("\nLatest block index:", last_block["index"])
print("Latest block fields:", list(last_block.keys()))

print("\nConsensus value:")
print(repr(last_block["consensus"]))

print("\nTimestamp:")
print(repr(last_block["timestamp"]))

print("\nMerkle root:")
print(last_block["merkle_root"])

print("\nStored block hash:")
print(last_block["block_hash"])

# Determine how the existing block hash was calculated.
block_without_hash = {
    k: v
    for k, v in last_block.items()
    if k != "block_hash"
}

formats = {
    "sorted_default": json.dumps(
        block_without_hash,
        sort_keys=True
    ),
    "sorted_compact": json.dumps(
        block_without_hash,
        sort_keys=True,
        separators=(",", ":")
    ),
    "insertion_default": json.dumps(
        block_without_hash
    ),
    "insertion_compact": json.dumps(
        block_without_hash,
        separators=(",", ":")
    )
}

print("\nHASH FORMAT COMPARISON")

matches = []

for name, serialized in formats.items():
    digest = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    matched = digest == last_block["block_hash"]

    print(f"{name}: {matched}")

    if matched:
        matches.append(name)

print("\nMatching serialization formats:", matches)

print("\nNO BLOCKCHAIN FILES MODIFIED")
print("=" * 65)


# %% Cell 9

# ============================================================
# STEP 9B: IDENTIFY EXISTING MERKLE ROOT FORMAT
# ============================================================

import json
import hashlib

with open(BLOCKCHAIN_PATH, "r") as f:
    saved_chain = json.load(f)

def sha256_hex(value):
    return hashlib.sha256(value).hexdigest()

print("=" * 65)
print("EXISTING BLOCKCHAIN MERKLE ROOT ANALYSIS")
print("=" * 65)

for block in saved_chain:

    transactions = block.get("transactions", [])

    if len(transactions) != 1:
        continue

    tx = transactions[0]

    # Test common transaction-hashing formats.
    compact_json = json.dumps(
        tx,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

    default_json = json.dumps(
        tx,
        sort_keys=True
    ).encode("utf-8")

    compact_hash = sha256_hex(compact_json)
    default_hash = sha256_hex(default_json)

    candidates = {
        "compact_transaction_hash": compact_hash,
        "default_transaction_hash": default_hash,
        "compact_hash_text_hashed": sha256_hex(
            compact_hash.encode("utf-8")
        ),
        "default_hash_text_hashed": sha256_hex(
            default_hash.encode("utf-8")
        ),
        "compact_hash_bytes_hashed": sha256_hex(
            bytes.fromhex(compact_hash)
        ),
        "default_hash_bytes_hashed": sha256_hex(
            bytes.fromhex(default_hash)
        )
    }

    print(f"\nBlock {block['index']}")
    print("Stored Merkle root:", block["merkle_root"])

    matches = [
        name
        for name, digest in candidates.items()
        if digest == block["merkle_root"]
    ]

    print("Matching formats:", matches or "NONE FOUND")

print("\n" + "=" * 65)
print("MERKLE FORMAT INSPECTION COMPLETE")
print("No existing blockchain files modified")
print("=" * 65)


# %% Cell 10

# ============================================================
# STEP 9C: COMMIT A FALCON-512 SIGNED BLOCK
# Preserves Blocks 0-4 and creates Block 5
# ============================================================

import os, json, hashlib, base64, getpass, shutil
from datetime import datetime, timezone

from pqcrypto.sign import falcon_512
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

AUDIT_DIR = os.path.join(
    PROJECT_DIR, "secure_updates", "blockchain_audit"
)

LEDGER_PATH = os.path.join(
    AUDIT_DIR, "healthcare_fl_blockchain.json"
)

VAULT_PATH = os.path.join(
    AUDIT_DIR, "validator_key_vault.json"
)

REGISTRY_PATH = os.path.join(
    AUDIT_DIR, "validator_public_registry.json"
)

BACKUP_PATH = os.path.join(
    AUDIT_DIR, "healthcare_fl_blockchain_before_signed_block.json"
)

def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")

def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()

def b64d(s):
    return base64.b64decode(s, validate=True)

def verify_existing_chain(chain):
    for i, block in enumerate(chain):
        assert block["index"] == i

        content = {
            k: v for k, v in block.items()
            if k != "block_hash"
        }
        assert digest(content) == block["block_hash"], (
            f"Block {i} hash mismatch"
        )

        if i > 0:
            assert block["previous_hash"] == (
                chain[i-1]["block_hash"]
            ), f"Block {i} previous hash mismatch"

        # Historical blocks each contain one transaction.
        if len(block["transactions"]) == 1:
            assert block["merkle_root"] == digest(
                block["transactions"][0]
            ), f"Block {i} Merkle mismatch"

    return True

with open(LEDGER_PATH) as f:
    chain = json.load(f)

with open(REGISTRY_PATH) as f:
    registry = json.load(f)

with open(VAULT_PATH) as f:
    vault = json.load(f)

assert verify_existing_chain(chain)
assert registry["quorum"] == 3

TX_ID = "falcon512_validator_quorum_activation_v1"

existing = [
    block for block in chain
    if any(
        tx.get("transaction_id") == TX_ID
        for tx in block.get("transactions", [])
    )
]

if existing:
    print("Security milestone already recorded.")
    print("Block index:", existing[0]["index"])
    print("No duplicate block created.")

else:
    # Ensure this is the original five-block ledger.
    assert len(chain) == 5, (
        "Unexpected blockchain length. "
        "Inspect before creating a new block."
    )

    transaction = {
        "transaction_id": TX_ID,
        "transaction_type": "VALIDATOR_SECURITY_MILESTONE",
        "signature_algorithm": "Falcon-512",
        "validator_count": 4,
        "required_quorum": 3,
        "verified_vote_count": 3,
        "validation_scope": "Local Colab simulation",
        "tests_passed": [
            "valid_signatures",
            "modified_proposal_rejected",
            "duplicate_votes_rejected",
            "insufficient_quorum_rejected",
            "forged_signature_rejected"
        ],
        "note": (
            "Cryptographic validator voting demonstrated "
            "locally; not distributed BFT consensus."
        )
    }

    validator_ids = [
        "validator_0",
        "validator_1",
        "validator_2"
    ]

    # This exact proposal is signed.
    # Its signatures are attached afterward.
    proposal_block = {
        "index": 5,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "previous_hash": chain[-1]["block_hash"],
        "transactions": [transaction],
        "merkle_root": digest(transaction),
        "validator_approvals": validator_ids,
        "consensus": "FALCON512_SIGNED_QUORUM_V1"
    }

    message = canonical(proposal_block)
    proposal_hash = hashlib.sha256(message).hexdigest()

    password = getpass.getpass(
        "Enter validator vault password: "
    )

    kdf = Scrypt(
        salt=b64d(vault["salt"]),
        length=32,
        n=vault["scrypt_n"],
        r=vault["scrypt_r"],
        p=vault["scrypt_p"]
    )

    key = kdf.derive(password.encode("utf-8"))
    cipher = AESGCM(key)

    signatures = []

    for validator_id in validator_ids:
        entry = vault["validators"][validator_id]

        private_key = cipher.decrypt(
            b64d(entry["nonce"]),
            b64d(entry["encrypted_private_key"]),
            validator_id.encode("utf-8")
        )

        signature = falcon_512.sign(
            private_key, message
        )

        signatures.append({
            "validator_id": validator_id,
            "proposal_hash": proposal_hash,
            "signature": base64.b64encode(
                signature
            ).decode("ascii")
        })

        del private_key

    del password, key, cipher

    # Independently verify all votes against public keys.
    valid_voters = set()

    for vote in signatures:
        validator_id = vote["validator_id"]

        assert validator_id not in valid_voters
        assert validator_id in registry["validators"]
        assert (
            registry["validators"][validator_id]["status"]
            == "active"
        )
        assert vote["proposal_hash"] == proposal_hash

        public_key = b64d(
            registry["validators"][validator_id]["public_key"]
        )

        result = falcon_512.verify(
            public_key,
            message,
            b64d(vote["signature"])
        )

        assert result is True or result is None
        valid_voters.add(validator_id)

    assert len(valid_voters) >= registry["quorum"]

    # Signatures are now included in the committed block.
    signed_block = dict(proposal_block)
    signed_block["validator_votes"] = signatures
    signed_block["block_hash"] = digest(signed_block)

    updated_chain = chain + [signed_block]

    assert verify_existing_chain(updated_chain)

    # Preserve the original ledger before committing.
    if not os.path.exists(BACKUP_PATH):
        shutil.copy2(LEDGER_PATH, BACKUP_PATH)

    # Save via temporary file, then replace.
    temp_path = LEDGER_PATH + ".tmp"

    with open(temp_path, "w") as f:
        json.dump(updated_chain, f, indent=2)
        f.flush()
        os.fsync(f.fileno())

    os.replace(temp_path, LEDGER_PATH)

    # Read saved ledger back and verify.
    with open(LEDGER_PATH) as f:
        saved_chain = json.load(f)

    assert verify_existing_chain(saved_chain)
    assert saved_chain[:5] == chain

    print("\n" + "=" * 60)
    print("SIGNED BLOCK COMMITTED SUCCESSFULLY")
    print("=" * 60)
    print("New block index:", signed_block["index"])
    print("Valid Falcon-512 signatures:", len(valid_voters))
    print("Required quorum:", registry["quorum"])
    print("Proposal hash:", proposal_hash)
    print("Block hash:", signed_block["block_hash"])
    print("Total blocks:", len(saved_chain))
    print("Historical blocks unchanged:", True)
    print("Blockchain integrity:", True)
    print("Backup:", BACKUP_PATH)
    print("\nBLOCK 5: SUCCESS")


# %% Cell 11

# ============================================================
# STEP 10: CORRECT GENESIS VERIFICATION
# NO BLOCK MODIFICATION OR HASH RECOMPUTATION
# ============================================================

import json
import copy
import os

# Reload the ORIGINAL saved blockchain from Google Drive
with open(LEDGER_PATH, "r") as f:
    chain = json.load(f)

with open(REGISTRY_PATH, "r") as f:
    registry = json.load(f)

# Use the original Step 10 verifier, not the temporary
# verifier that modified genesis and recomputed hashes.
results = verify_saved_blockchain(chain, registry)

# The original verifier already checked Block 0's hash,
# index and other applicable integrity rules.
# Its only reported error was the unrecognized GENESIS label.
for r in results:
    if r["block"] == 0:
        genesis = chain[0]

        assert genesis["index"] == 0
        assert genesis["consensus"] == "GENESIS"
        assert genesis["transactions"] == []

        # Remove only the unsupported-consensus classification.
        # Do not hide any genuine integrity errors.
        r["errors"] = [
            error for error in r["errors"]
            if error != "Unknown consensus type"
        ]

        r["status"] = (
            "VALID" if not r["errors"] else "INVALID"
        )

print("=" * 65)
print("CORRECTED INDEPENDENT BLOCKCHAIN VERIFICATION")
print("=" * 65)

for r in results:
    print(
        f"Block {r['block']}: {r['status']} | "
        f"{r['consensus']} | "
        f"Verified signatures: {r['valid_signatures']}"
    )

    for error in r["errors"]:
        print("  ERROR:", error)

overall_valid = all(
    r["status"] == "VALID"
    for r in results
)

print("\nTotal blocks:", len(chain))
print("Overall blockchain verification:", overall_valid)

assert overall_valid, (
    "Blockchain verification failed; inspect reported errors."
)

print("\nSTEP 10: INDEPENDENT VERIFICATION PASSED")
print("Saved blockchain modified: NO")
