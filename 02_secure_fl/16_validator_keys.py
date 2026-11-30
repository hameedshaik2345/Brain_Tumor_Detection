# Extracted from FL_Training_Final (3).ipynb, zero-based cells 140–140.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 140

# ============================================================
# STEP 6: GENERATE FALCON-512 VALIDATOR KEYS
# ============================================================

import os
import json
import oqs
import hashlib
import getpass

from Crypto.Cipher import AES

BLOCKCHAIN_DIR = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "blockchain_audit"
)

os.makedirs(BLOCKCHAIN_DIR, exist_ok=True)

VALIDATOR_VAULT_PATH = os.path.join(
    BLOCKCHAIN_DIR,
    "validator_private_keys.enc"
)

VALIDATOR_REGISTRY_PATH = os.path.join(
    BLOCKCHAIN_DIR,
    "validator_public_keys.json"
)

# Never overwrite an existing validator identity vault.
if os.path.exists(VALIDATOR_VAULT_PATH) or os.path.exists(VALIDATOR_REGISTRY_PATH):
    raise FileExistsError(
        "Validator key files already exist. Stop here to avoid replacing identities."
    )

ALGORITHM = "Falcon-512"

print("Generating four Falcon-512 validator identities...")

VALIDATOR_PRIVATE_KEYS = {}
VALIDATOR_PUBLIC_REGISTRY = {}

# Generate four independent key pairs.
for validator_id in VALIDATORS:

    with oqs.Signature(ALGORITHM) as signer:

        public_key = signer.generate_keypair()
        private_key = signer.export_secret_key()

    VALIDATOR_PRIVATE_KEYS[validator_id] = private_key

    VALIDATOR_PUBLIC_REGISTRY[validator_id] = {
        "algorithm": ALGORITHM,
        "public_key_hex": public_key.hex()
    }

    print(
        f"{validator_id}: "
        f"public key generated ({len(public_key)} bytes)"
    )

# ------------------------------------------------------------
# Encrypt private keys before saving them
# ------------------------------------------------------------

password = getpass.getpass(
    "Create a password to encrypt the validator private-key vault: "
)

if len(password) < 12:
    raise ValueError("Use a password with at least 12 characters.")

salt = os.urandom(16)
nonce = os.urandom(12)

derived_key = hashlib.scrypt(
    password.encode("utf-8"),
    salt=salt,
    n=2**14,
    r=8,
    p=1,
    dklen=32
)

private_key_payload = {
    validator_id: private_key.hex()
    for validator_id, private_key in VALIDATOR_PRIVATE_KEYS.items()
}

plaintext = json.dumps(
    private_key_payload,
    sort_keys=True
).encode("utf-8")

cipher = AES.new(derived_key, AES.MODE_GCM, nonce=nonce)

ciphertext, auth_tag = cipher.encrypt_and_digest(plaintext)

encrypted_vault = {
    "format": "Healthcare-FL-Falcon-Validator-Vault-v1",
    "kdf": "scrypt",
    "cipher": "AES-256-GCM",
    "salt": salt.hex(),
    "nonce": nonce.hex(),
    "ciphertext": ciphertext.hex(),
    "auth_tag": auth_tag.hex()
}

# Save encrypted private-key vault
with open(VALIDATOR_VAULT_PATH, "w") as f:
    json.dump(encrypted_vault, f, indent=4)

# Save public registry separately
public_registry = {
    "algorithm": ALGORITHM,
    "validator_count": len(VALIDATORS),
    "validators": VALIDATOR_PUBLIC_REGISTRY
}

with open(VALIDATOR_REGISTRY_PATH, "w") as f:
    json.dump(public_registry, f, indent=4)

# Clear temporary password and plaintext references
del password
del derived_key
del plaintext
del private_key_payload

print("\n" + "=" * 65)
print("FALCON-512 VALIDATOR KEYS GENERATED")
print("=" * 65)

print("Algorithm:", ALGORITHM)
print("Validators:", len(VALIDATORS))
print("Private keys: Encrypted using AES-256-GCM")
print("Key derivation: scrypt")
print("Public registry:", VALIDATOR_REGISTRY_PATH)
print("Encrypted vault:", VALIDATOR_VAULT_PATH)

assert len(VALIDATOR_PRIVATE_KEYS) == 4
assert len(VALIDATOR_PUBLIC_REGISTRY) == 4
assert os.path.exists(VALIDATOR_VAULT_PATH)
assert os.path.exists(VALIDATOR_REGISTRY_PATH)

print("\nVALIDATOR KEY GENERATION: SUCCESS")
