# Extracted from Healthcare_Project_Continuation_ipynb.ipynb, zero-based cells 5–7.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 5

# ==========================================================
# STEP 6: CREATE ENCRYPTED FALCON-512 VALIDATOR KEY VAULT
# ==========================================================

import os
import json
import base64
import getpass
from datetime import datetime, timezone

from pqcrypto.sign import falcon_512
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

BLOCKCHAIN_DIR = os.path.join(
    PROJECT_DIR, "secure_updates", "blockchain_audit"
)

VAULT_PATH = os.path.join(
    BLOCKCHAIN_DIR, "validator_key_vault.json"
)

REGISTRY_PATH = os.path.join(
    BLOCKCHAIN_DIR, "validator_public_registry.json"
)

os.makedirs(BLOCKCHAIN_DIR, exist_ok=True)

# Do not overwrite keys from a previous run.
if os.path.exists(VAULT_PATH) or os.path.exists(REGISTRY_PATH):
    raise FileExistsError(
        "Validator key files already exist. "
        "Do not regenerate or overwrite them."
    )

password = getpass.getpass(
    "Create a password for the validator key vault: "
)

confirm = getpass.getpass(
    "Confirm the password: "
)

if password != confirm:
    raise ValueError("Passwords do not match.")

if len(password) < 12:
    raise ValueError("Use a password of at least 12 characters.")

def encode(data):
    return base64.b64encode(data).decode("ascii")

# One shared vault password encrypts all four private keys.
salt = os.urandom(16)

kdf = Scrypt(
    salt=salt,
    length=32,
    n=2**15,
    r=8,
    p=1
)

encryption_key = kdf.derive(password.encode("utf-8"))
aesgcm = AESGCM(encryption_key)

vault = {
    "version": 1,
    "algorithm": "Falcon-512",
    "encryption": "AES-256-GCM",
    "kdf": "scrypt",
    "salt": encode(salt),
    "scrypt_n": 2**15,
    "scrypt_r": 8,
    "scrypt_p": 1,
    "validators": {}
}

registry = {
    "version": 1,
    "signature_algorithm": "Falcon-512",
    "quorum": 3,
    "total_validators": 4,
    "validators": {}
}

for i in range(4):
    validator_id = f"validator_{i}"

    public_key, secret_key = falcon_512.generate_keypair()

    nonce = os.urandom(12)

    encrypted_key = aesgcm.encrypt(
        nonce,
        secret_key,
        validator_id.encode("utf-8")
    )

    vault["validators"][validator_id] = {
        "nonce": encode(nonce),
        "encrypted_private_key": encode(encrypted_key)
    }

    registry["validators"][validator_id] = {
        "public_key": encode(public_key),
        "status": "active"
    }

    print(f"{validator_id}: key pair generated")

# Write new files; never overwrite existing files.
def save_new_json(path, data):
    with open(path, "x") as f:
        json.dump(data, f, indent=2)

save_new_json(VAULT_PATH, vault)
save_new_json(REGISTRY_PATH, registry)

# Avoid keeping the vault password and derived key in memory.
del password, confirm, encryption_key, aesgcm
del secret_key

print("\n" + "=" * 60)
print("BLOCKCHAIN VALIDATOR KEY SETUP COMPLETE")
print("=" * 60)

print("Validators:", len(registry["validators"]))
print("Required quorum:", registry["quorum"])
print("Signature algorithm: Falcon-512")
print("Private keys encrypted: YES")
print("Existing blockchain modified: NO")
print("Existing hospital key vault modified: NO")
print("\nEncrypted vault:", VAULT_PATH)
print("Public registry:", REGISTRY_PATH)


# %% Cell 6

# ============================================================
# STEP 7: FALCON-512 VALIDATOR VOTING AND QUORUM VERIFICATION
# READ-ONLY BLOCKCHAIN TEST
# ============================================================

import os
import json
import base64
import hashlib
import getpass

from pqcrypto.sign import falcon_512
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

BLOCKCHAIN_DIR = os.path.join(
    PROJECT_DIR, "secure_updates", "blockchain_audit"
)

VAULT_PATH = os.path.join(
    BLOCKCHAIN_DIR, "validator_key_vault.json"
)

REGISTRY_PATH = os.path.join(
    BLOCKCHAIN_DIR, "validator_public_registry.json"
)

BLOCKCHAIN_PATH = os.path.join(
    BLOCKCHAIN_DIR, "healthcare_fl_blockchain.json"
)

with open(VAULT_PATH, "r") as f:
    vault = json.load(f)

with open(REGISTRY_PATH, "r") as f:
    registry = json.load(f)

with open(BLOCKCHAIN_PATH, "r") as f:
    chain = json.load(f)

def decode(value):
    return base64.b64decode(value, validate=True)

def canonical_bytes(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

# Bind signatures to a specific proposed successor of Block 4.
# This is a TEST proposal, not a committed blockchain block.
proposal = {
    "protocol": "Healthcare-FL-Validator-Vote-v1",
    "block_index": len(chain),
    "previous_block_hash": chain[-1]["block_hash"],
    "transaction_ids": ["validator_signature_test"],
    "purpose": "Test real Falcon-512 validator quorum"
}

proposal_bytes = canonical_bytes(proposal)
proposal_hash = hashlib.sha256(proposal_bytes).hexdigest()

print("Proposed block index:", proposal["block_index"])
print("Proposal SHA-256:", proposal_hash)

# Derive the decryption key from the vault password.
password = getpass.getpass(
    "\nEnter your validator vault password: "
)

kdf = Scrypt(
    salt=decode(vault["salt"]),
    length=32,
    n=vault["scrypt_n"],
    r=vault["scrypt_r"],
    p=vault["scrypt_p"]
)

key = kdf.derive(password.encode("utf-8"))
aesgcm = AESGCM(key)

# This is a local demonstration of 3 independent key identities.
selected_validators = [
    "validator_0",
    "validator_1",
    "validator_2"
]

votes = []

for validator_id in selected_validators:

    entry = vault["validators"][validator_id]

    private_key = aesgcm.decrypt(
        decode(entry["nonce"]),
        decode(entry["encrypted_private_key"]),
        validator_id.encode("utf-8")
    )

    signature = falcon_512.sign(
        private_key,
        proposal_bytes
    )

    votes.append({
        "validator_id": validator_id,
        "proposal_hash": proposal_hash,
        "signature": base64.b64encode(
            signature
        ).decode("ascii")
    })

    print("Signed by:", validator_id)

    del private_key

# Verify votes against registered public keys.
valid_voters = set()

for vote in votes:

    validator_id = vote["validator_id"]

    if validator_id in valid_voters:
        continue

    public_record = registry["validators"].get(
        validator_id
    )

    if not public_record:
        continue

    if public_record.get("status") != "active":
        continue

    if vote["proposal_hash"] != proposal_hash:
        continue

    public_key = decode(
        public_record["public_key"]
    )

    signature = decode(vote["signature"])

    try:
        verified = falcon_512.verify(
            public_key,
            proposal_bytes,
            signature
        )

        if verified is True or verified is None:
            valid_voters.add(validator_id)

    except (ValueError, TypeError):
        pass

required_quorum = registry["quorum"]

print("\n" + "=" * 60)
print("VALIDATOR VOTING RESULTS")
print("=" * 60)

print("Registered validators:",
      registry["total_validators"])

print("Required quorum:", required_quorum)

print("Valid signed votes:", len(valid_voters))

print("Approved validators:",
      sorted(valid_voters))

quorum_achieved = len(valid_voters) >= required_quorum

print("Quorum achieved:", quorum_achieved)

assert quorum_achieved

print("\nFALCON-512 VALIDATOR QUORUM TEST: PASSED")
print("Existing blockchain modified: NO")

# Clear references to password-derived secrets.
del password, key, aesgcm


# %% Cell 7

# ============================================================
# STEP 8: ATTACK TESTS FOR FALCON-512 VALIDATOR VOTING
# ============================================================

import json
import base64
import hashlib
import copy

from pqcrypto.sign import falcon_512

def canonical_bytes(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

def verify_quorum(proposal_data, submitted_votes, registry):
    """
    Verify a proposal against cryptographically signed votes.
    Each validator can contribute at most one valid vote.
    """

    message = canonical_bytes(proposal_data)
    expected_hash = hashlib.sha256(message).hexdigest()

    valid_voters = set()

    for vote in submitted_votes:

        validator_id = vote.get("validator_id")

        if validator_id in valid_voters:
            continue

        public_record = registry["validators"].get(
            validator_id
        )

        if not public_record:
            continue

        if public_record.get("status") != "active":
            continue

        if vote.get("proposal_hash") != expected_hash:
            continue

        try:
            public_key = base64.b64decode(
                public_record["public_key"],
                validate=True
            )

            signature = base64.b64decode(
                vote["signature"],
                validate=True
            )

            verified = falcon_512.verify(
                public_key,
                message,
                signature
            )

            if verified is True or verified is None:
                valid_voters.add(validator_id)

        except (ValueError, TypeError, KeyError):
            continue

    required = registry["quorum"]

    return {
        "valid_votes": len(valid_voters),
        "required_quorum": required,
        "approved": len(valid_voters) >= required,
        "valid_validators": sorted(valid_voters)
    }


print("=" * 65)
print("FALCON-512 BLOCKCHAIN SECURITY ATTACK TESTS")
print("=" * 65)

# TEST 1: Three genuine votes
result_1 = verify_quorum(
    proposal,
    votes,
    registry
)

print("\nTEST 1: Genuine validator votes")
print(result_1)
assert result_1["approved"] is True


# TEST 2: Tamper with proposal AFTER signing
tampered_proposal = copy.deepcopy(proposal)
tampered_proposal["purpose"] = "Maliciously modified proposal"

result_2 = verify_quorum(
    tampered_proposal,
    votes,
    registry
)

print("\nTEST 2: Modified proposal")
print(result_2)
assert result_2["approved"] is False


# TEST 3: Duplicate one validator's vote
duplicate_votes = [
    votes[0],
    votes[0],
    votes[0]
]

result_3 = verify_quorum(
    proposal,
    duplicate_votes,
    registry
)

print("\nTEST 3: Duplicate validator votes")
print(result_3)
assert result_3["valid_votes"] == 1
assert result_3["approved"] is False


# TEST 4: Only two valid validators
insufficient_votes = votes[:2]

result_4 = verify_quorum(
    proposal,
    insufficient_votes,
    registry
)

print("\nTEST 4: Insufficient quorum")
print(result_4)
assert result_4["approved"] is False


# TEST 5: Forged signature
forged_votes = copy.deepcopy(votes)

forged_signature = bytearray(
    base64.b64decode(forged_votes[2]["signature"])
)

forged_signature[0] ^= 0x01

forged_votes[2]["signature"] = base64.b64encode(
    bytes(forged_signature)
).decode("ascii")

result_5 = verify_quorum(
    proposal,
    forged_votes,
    registry
)

print("\nTEST 5: Forged validator signature")
print(result_5)
assert result_5["valid_votes"] == 2
assert result_5["approved"] is False


print("\n" + "=" * 65)
print("ALL FIVE VALIDATOR SECURITY TESTS PASSED")
print("Existing blockchain modified: NO")
print("=" * 65)
