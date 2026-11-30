# Extracted from Healthcare_Project_Continuation_ipynb.ipynb, zero-based cells 12–16.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 12

# ============================================================
# STEP 11: SIGNED BLOCKCHAIN TAMPER-DETECTION TESTS
# NO SAVED FILES ARE MODIFIED
# ============================================================

import copy
import json
import base64
import hashlib

# Use the blockchain and verifier from Step 10.
with open(LEDGER_PATH, "r") as f:
    original_chain = json.load(f)

with open(REGISTRY_PATH, "r") as f:
    public_registry = json.load(f)

def verify_with_genesis_support(test_chain, registry):
    """
    Run the original independent verifier.
    GENESIS is valid only at index 0, with no transactions.
    Do not alter block contents or recompute any hashes.
    """

    results = verify_saved_blockchain(
        test_chain, registry
    )

    for result in results:
        if result["block"] == 0:
            genesis = test_chain[0]

            if (
                genesis.get("index") == 0
                and genesis.get("consensus") == "GENESIS"
                and genesis.get("transactions") == []
            ):
                result["errors"] = [
                    err for err in result["errors"]
                    if err != "Unknown consensus type"
                ]

                result["status"] = (
                    "VALID"
                    if not result["errors"]
                    else "INVALID"
                )

    return results

def chain_is_valid(test_chain):
    results = verify_with_genesis_support(
        test_chain, public_registry
    )
    return all(
        result["status"] == "VALID"
        for result in results
    )

print("=" * 65)
print("FALCON-512 SIGNED BLOCKCHAIN TAMPER TESTS")
print("=" * 65)

# TEST 1: Original blockchain
test_1 = chain_is_valid(original_chain)

print("\nTEST 1: Original blockchain")
print("Accepted:", test_1)

assert test_1 is True


# TEST 2: Modify one signed vote
tampered_signature_chain = copy.deepcopy(original_chain)

signature_text = (
    tampered_signature_chain[5]
    ["validator_votes"][0]["signature"]
)

signature_bytes = bytearray(
    base64.b64decode(signature_text)
)

signature_bytes[0] ^= 1

tampered_signature_chain[5][
    "validator_votes"
][0]["signature"] = base64.b64encode(
    bytes(signature_bytes)
).decode("ascii")

test_2 = chain_is_valid(tampered_signature_chain)

print("\nTEST 2: Modified Falcon-512 signature")
print("Accepted:", test_2)

assert test_2 is False


# TEST 3: Remove one validator's vote
missing_vote_chain = copy.deepcopy(original_chain)

missing_vote_chain[5][
    "validator_votes"
].pop()

test_3 = chain_is_valid(missing_vote_chain)

print("\nTEST 3: Removed validator vote")
print("Accepted:", test_3)

assert test_3 is False


# TEST 4: Modify signed transaction
tampered_transaction_chain = copy.deepcopy(
    original_chain
)

tampered_transaction_chain[5][
    "transactions"
][0]["required_quorum"] = 1

test_4 = chain_is_valid(
    tampered_transaction_chain
)

print("\nTEST 4: Modified signed transaction")
print("Accepted:", test_4)

assert test_4 is False


# Verify saved blockchain is still intact.
with open(LEDGER_PATH, "r") as f:
    saved_chain = json.load(f)

assert saved_chain == original_chain
assert chain_is_valid(saved_chain)

print("\n" + "=" * 65)
print("ALL SIGNED BLOCKCHAIN TAMPER TESTS PASSED")
print("Saved blockchain unchanged: True")
print("Saved blockchain valid: True")
print("=" * 65)


# %% Cell 13

# ============================================================
# STEP 12: ADVANCED BLOCKCHAIN SECURITY TESTS
# ATTACKERS RECOMPUTE HASHES AFTER TAMPERING
# ============================================================

import copy
import json
import hashlib
import base64

# Load original ledger and public registry
with open(LEDGER_PATH, "r") as f:
    original_chain = json.load(f)

with open(REGISTRY_PATH, "r") as f:
    public_registry = json.load(f)

def canonical_json(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

def compute_hash(obj):
    return hashlib.sha256(
        canonical_json(obj)
    ).hexdigest()

def repair_block_hash(block):
    """
    Recalculate the block hash after attacker modification.
    This simulates an attacker who understands SHA-256.
    """
    data = {
        key: value
        for key, value in block.items()
        if key != "block_hash"
    }

    block["block_hash"] = compute_hash(data)

def inspect_attack(label, modified_chain):

    results = verify_with_genesis_support(
        modified_chain,
        public_registry
    )

    signed_block_result = results[5]

    # Check whether the attacker correctly recomputed
    # the SHA-256 hash of Block 5.
    modified_block = modified_chain[5]

    expected_hash = compute_hash({
        k: v
        for k, v in modified_block.items()
        if k != "block_hash"
    })

    hash_valid = (
        expected_hash == modified_block["block_hash"]
    )

    accepted = all(
        r["status"] == "VALID"
        for r in results
    )

    print("\n" + label)
    print("Recomputed block hash valid:", hash_valid)
    print("Verified Falcon-512 signatures:",
          signed_block_result["valid_signatures"])
    print("Attack accepted:", accepted)
    print("Verification errors:",
          signed_block_result["errors"])

    assert hash_valid, "Attack hash should be valid"
    assert not accepted, "Attack should be rejected"

    # Require the cryptographic checks to contribute
    # to the rejection, not only the ordinary hash chain.
    assert any(
        "Falcon" in error
        or "quorum" in error.lower()
        or "Merkle" in error
        for error in signed_block_result["errors"]
    )


print("=" * 68)
print("ADVANCED BLOCKCHAIN ATTACK TESTS")
print("=" * 68)

# ------------------------------------------------------------
# TEST 1: Tamper with transaction; recompute Merkle and hash
# ------------------------------------------------------------
attack_1 = copy.deepcopy(original_chain)

attack_1[5]["transactions"][0][
    "required_quorum"
] = 1

attack_1[5]["merkle_root"] = compute_hash(
    attack_1[5]["transactions"][0]
)

repair_block_hash(attack_1[5])

inspect_attack(
    "TEST 1: Modified transaction with repaired hashes",
    attack_1
)


# ------------------------------------------------------------
# TEST 2: Forge signature; recompute block hash
# ------------------------------------------------------------
attack_2 = copy.deepcopy(original_chain)

signature = bytearray(
    base64.b64decode(
        attack_2[5]["validator_votes"][0]["signature"]
    )
)

signature[0] ^= 1

attack_2[5]["validator_votes"][0]["signature"] = (
    base64.b64encode(
        bytes(signature)
    ).decode("ascii")
)

repair_block_hash(attack_2[5])

inspect_attack(
    "TEST 2: Forged signature with repaired block hash",
    attack_2
)


# ------------------------------------------------------------
# TEST 3: Remove one vote; recompute block hash
# ------------------------------------------------------------
attack_3 = copy.deepcopy(original_chain)

attack_3[5]["validator_votes"].pop()

# Keep original proposal and approvals unchanged.
# Only one signed vote has been removed.
repair_block_hash(attack_3[5])

inspect_attack(
    "TEST 3: Insufficient quorum with repaired block hash",
    attack_3
)


# ------------------------------------------------------------
# Confirm original saved ledger is unchanged
# ------------------------------------------------------------
with open(LEDGER_PATH, "r") as f:
    saved_chain = json.load(f)

assert saved_chain == original_chain
assert all(
    r["status"] == "VALID"
    for r in verify_with_genesis_support(
        saved_chain,
        public_registry
    )
)

print("\n" + "=" * 68)
print("ALL THREE ADVANCED SECURITY TESTS PASSED")
print("Saved blockchain unchanged: True")
print("Saved blockchain valid: True")
print("=" * 68)


# %% Cell 14

# ============================================================
# STEP 13: SAVE BLOCKCHAIN SECURITY AUDIT REPORT
# ============================================================

import os
import json
import hashlib
import copy
import base64
from datetime import datetime, timezone

AUDIT_DIR = os.path.join(
    PROJECT_DIR, "secure_updates", "blockchain_audit"
)

REPORT_PATH = os.path.join(
    AUDIT_DIR, "blockchain_security_audit_report.json"
)

# Load the saved evidence again
with open(LEDGER_PATH, "r") as f:
    audit_chain = json.load(f)

with open(REGISTRY_PATH, "r") as f:
    audit_registry = json.load(f)

def sha256_json(obj):
    return hashlib.sha256(
        json.dumps(
            obj, sort_keys=True,
            separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()

def verify_audit(test_chain):
    results = verify_with_genesis_support(
        test_chain, audit_registry
    )
    return results, all(
        r["status"] == "VALID" for r in results
    )

# Verify the original saved ledger
baseline_results, baseline_valid = verify_audit(audit_chain)
assert baseline_valid
assert len(audit_chain) == 6

# Replay the three advanced attacks
tests = []

# Attack 1: altered transaction, repaired hashes
a1 = copy.deepcopy(audit_chain)
a1[5]["transactions"][0]["required_quorum"] = 1
a1[5]["merkle_root"] = sha256_json(a1[5]["transactions"][0])
a1[5]["block_hash"] = sha256_json({
    k: v for k, v in a1[5].items() if k != "block_hash"
})
r1, accepted1 = verify_audit(a1)
tests.append({
    "test": "Modified transaction with repaired hashes",
    "accepted": accepted1,
    "block_5_errors": r1[5]["errors"]
})

# Attack 2: forged signature, repaired block hash
a2 = copy.deepcopy(audit_chain)
sig = bytearray(base64.b64decode(
    a2[5]["validator_votes"][0]["signature"]
))
sig[0] ^= 1
a2[5]["validator_votes"][0]["signature"] = (
    base64.b64encode(bytes(sig)).decode("ascii")
)
a2[5]["block_hash"] = sha256_json({
    k: v for k, v in a2[5].items() if k != "block_hash"
})
r2, accepted2 = verify_audit(a2)
tests.append({
    "test": "Forged validator signature with repaired hash",
    "accepted": accepted2,
    "block_5_errors": r2[5]["errors"]
})

# Attack 3: missing vote, repaired block hash
a3 = copy.deepcopy(audit_chain)
a3[5]["validator_votes"].pop()
a3[5]["block_hash"] = sha256_json({
    k: v for k, v in a3[5].items() if k != "block_hash"
})
r3, accepted3 = verify_audit(a3)
tests.append({
    "test": "Insufficient quorum with repaired hash",
    "accepted": accepted3,
    "block_5_errors": r3[5]["errors"]
})

assert all(not t["accepted"] for t in tests)

# Public-key registry fingerprint provides a reference
# for independently comparing the registry later.
registry_sha256 = hashlib.sha256(
    open(REGISTRY_PATH, "rb").read()
).hexdigest()

report = {
    "report_type": "Blockchain Security Audit",
    "generated_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "project": "Secure Federated Brain Tumor Detection",
    "total_blocks": len(audit_chain),
    "historical_simulated_blocks": [0, 1, 2, 3, 4],
    "falcon512_signed_blocks": [5],
    "block_5_hash": audit_chain[5]["block_hash"],
    "validator_registry_sha256": registry_sha256,
    "signature_algorithm": "Falcon-512",
    "validators_registered": 4,
    "required_quorum": 3,
    "block_5_verified_signatures": (
        baseline_results[5]["valid_signatures"]
    ),
    "blockchain_integrity_valid": baseline_valid,
    "security_tests": tests,
    "all_attack_tests_rejected": True,
    "limitations": [
        "Validator identities share one Colab environment",
        "No independent distributed BFT consensus",
        "Blocks 0-4 have simulated approvals, not signatures",
        "Ledger and public registry require trusted protection",
        "No zero-knowledge proofs or CKKS secure aggregation "
        "implemented in this blockchain prototype"
    ]
}

# Avoid silently overwriting a prior audit report
if os.path.exists(REPORT_PATH):
    raise FileExistsError(
        "Audit report already exists. "
        "Preserve the existing report before creating another."
    )

with open(REPORT_PATH, "x") as f:
    json.dump(report, f, indent=2)

# Confirm the saved report can be loaded
with open(REPORT_PATH, "r") as f:
    saved_report = json.load(f)

assert saved_report == report

print("=" * 65)
print("BLOCKCHAIN SECURITY AUDIT REPORT SAVED")
print("=" * 65)
print("Blockchain blocks:", report["total_blocks"])
print("Signed blocks:", report["falcon512_signed_blocks"])
print(
    "Verified Falcon-512 signatures:",
    report["block_5_verified_signatures"]
)
print("Advanced attacks tested:", len(tests))
print("All attacks rejected:", report["all_attack_tests_rejected"])
print("Blockchain valid:", report["blockchain_integrity_valid"])
print("\nReport saved to:")
print(REPORT_PATH)
print("\nSTEP 13: SUCCESS")


# %% Cell 15

# ============================================================
# STEP 14: SAVE REUSABLE BLOCKCHAIN VERIFIER
# ============================================================

import os
import textwrap

AUDIT_DIR = os.path.join(
    PROJECT_DIR, "secure_updates", "blockchain_audit"
)

MODULE_PATH = os.path.join(
    AUDIT_DIR, "blockchain_verifier.py"
)

module_code = r'''
import json
import hashlib
import base64
from pqcrypto.sign import falcon_512


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_obj(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def verify_chain(chain, registry):
    results = []

    for index, block in enumerate(chain):
        errors = []

        if block.get("index") != index:
            errors.append("Invalid block index")

        if index > 0:
            if block.get("previous_hash") != chain[index - 1].get(
                "block_hash"
            ):
                errors.append("Broken previous-hash link")

        block_content = {
            k: v for k, v in block.items()
            if k != "block_hash"
        }

        if sha256_obj(block_content) != block.get("block_hash"):
            errors.append("Invalid block hash")

        txs = block.get("transactions", [])

        if len(txs) == 1:
            if sha256_obj(txs[0]) != block.get("merkle_root"):
                errors.append("Invalid Merkle root")

        elif len(txs) > 1:
            errors.append(
                "Multi-transaction Merkle verification unavailable"
            )

        valid_signers = set()
        consensus = block.get("consensus")

        if consensus == "GENESIS":
            if index != 0 or txs:
                errors.append("Invalid genesis block")

        elif consensus == "SIMULATED_BFT_QUORUM":
            # Historical simulated approvals.
            pass

        elif consensus == "FALCON512_SIGNED_QUORUM_V1":
            proposal = {
                k: v for k, v in block.items()
                if k not in ("validator_votes", "block_hash")
            }

            message = canonical(proposal)
            expected_hash = hashlib.sha256(message).hexdigest()

            votes = block.get("validator_votes", [])
            approvals = block.get("validator_approvals", [])

            if len(approvals) != len(set(approvals)):
                errors.append("Duplicate validator approvals")

            if set(approvals) != {
                v.get("validator_id") for v in votes
            }:
                errors.append("Vote identities mismatch")

            for vote in votes:
                validator_id = vote.get("validator_id")

                if validator_id in valid_signers:
                    continue

                record = registry.get("validators", {}).get(
                    validator_id
                )

                if not record or record.get("status") != "active":
                    continue

                if vote.get("proposal_hash") != expected_hash:
                    continue

                try:
                    public_key = base64.b64decode(
                        record["public_key"], validate=True
                    )
                    signature = base64.b64decode(
                        vote["signature"], validate=True
                    )

                    result = falcon_512.verify(
                        public_key, message, signature
                    )

                    if result is True or result is None:
                        valid_signers.add(validator_id)

                except (ValueError, TypeError, KeyError):
                    continue

            if len(valid_signers) < registry.get("quorum", 3):
                errors.append("Insufficient valid Falcon-512 votes")

        else:
            errors.append("Unknown consensus type")

        results.append({
            "block": index,
            "consensus": consensus,
            "status": "VALID" if not errors else "INVALID",
            "valid_signatures": len(valid_signers),
            "errors": errors
        })

    return results


def verify_files(ledger_path, registry_path):
    with open(ledger_path) as f:
        chain = json.load(f)

    with open(registry_path) as f:
        registry = json.load(f)

    return verify_chain(chain, registry)
'''

# Protect an existing module from accidental overwriting.
if os.path.exists(MODULE_PATH):
    raise FileExistsError(
        "Verifier module already exists. "
        "Inspect it before replacing."
    )

with open(MODULE_PATH, "x") as f:
    f.write(textwrap.dedent(module_code))

print("=" * 60)
print("REUSABLE BLOCKCHAIN VERIFIER SAVED")
print("=" * 60)
print("Module:", MODULE_PATH)
print("Saved blockchain modified: NO")
print("\nSTEP 14: SUCCESS")


# %% Cell 16

# ============================================================
# STEP 15: TEST REUSABLE BLOCKCHAIN VERIFIER
# ============================================================

import os
import sys
import importlib

AUDIT_DIR = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "blockchain_audit"
)

LEDGER_PATH = os.path.join(
    AUDIT_DIR,
    "healthcare_fl_blockchain.json"
)

REGISTRY_PATH = os.path.join(
    AUDIT_DIR,
    "validator_public_registry.json"
)

# Allow Python to import the saved verifier module
if AUDIT_DIR not in sys.path:
    sys.path.insert(0, AUDIT_DIR)

import blockchain_verifier
importlib.reload(blockchain_verifier)

# Verify using ONLY the saved module and file paths
results = blockchain_verifier.verify_files(
    LEDGER_PATH,
    REGISTRY_PATH
)

print("=" * 65)
print("PERMANENT BLOCKCHAIN VERIFIER TEST")
print("=" * 65)

for result in results:
    print(
        f"Block {result['block']}: "
        f"{result['status']} | "
        f"{result['consensus']} | "
        f"Signatures: {result['valid_signatures']}"
    )

    for error in result["errors"]:
        print("  ERROR:", error)

overall_valid = all(
    r["status"] == "VALID"
    for r in results
)

signed_blocks = [
    r for r in results
    if r["consensus"] == "FALCON512_SIGNED_QUORUM_V1"
]

print("\nTotal blocks:", len(results))
print("Signed blocks:", len(signed_blocks))
print("Blockchain valid:", overall_valid)

assert len(results) == 6
assert overall_valid
assert len(signed_blocks) == 1
assert signed_blocks[0]["valid_signatures"] == 3

print("\nSTEP 15: PERMANENT VERIFIER TEST PASSED")
print("Existing blockchain modified: NO")
