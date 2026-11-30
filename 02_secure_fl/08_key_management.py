# Extracted from FL_Training_Final (3).ipynb, zero-based cells 86–90.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 86
# STEP 13.38: TEST KEY IMPORT AND EXPORT

import oqs

# --------------------------------------------------
# 1. FALCON-512 KEY RESTORATION
# --------------------------------------------------

with oqs.Signature("Falcon-512") as original_signer:

    falcon_public_key = original_signer.generate_keypair()
    falcon_secret_key = original_signer.export_secret_key()

message = b"Healthcare FL persistent identity verification"

with oqs.Signature(
    "Falcon-512",
    secret_key=falcon_secret_key
) as restored_signer:

    restored_signature = restored_signer.sign(message)

with oqs.Signature("Falcon-512") as verifier:

    falcon_verified = verifier.verify(
        message,
        restored_signature,
        falcon_public_key
    )

# --------------------------------------------------
# 2. KYBER512 KEY RESTORATION
# --------------------------------------------------

with oqs.KeyEncapsulation("Kyber512") as original_kem:

    kyber_public_key = original_kem.generate_keypair()
    kyber_secret_key = original_kem.export_secret_key()

with oqs.KeyEncapsulation(
    "Kyber512",
    secret_key=kyber_secret_key
) as restored_kem:

    ciphertext, sender_secret = oqs.KeyEncapsulation(
        "Kyber512"
    ).encap_secret(kyber_public_key)

    receiver_secret = restored_kem.decap_secret(ciphertext)

kyber_verified = sender_secret == receiver_secret

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

print("=" * 60)
print("PERSISTENT KEY RESTORATION TEST")
print("=" * 60)

print("Falcon public key size:", len(falcon_public_key))
print("Falcon secret key size:", len(falcon_secret_key))
print("Falcon signature verification:", falcon_verified)

print("\nKyber public key size:", len(kyber_public_key))
print("Kyber secret key size:", len(kyber_secret_key))
print("Kyber encapsulation/decapsulation:", kyber_verified)

assert falcon_verified
assert kyber_verified

print("\nKEY IMPORT/EXPORT TEST: SUCCESS")


# %% Cell 87
# STEP 13.39: GENERATE PERSISTENT CRYPTOGRAPHIC IDENTITIES

import os
import json
import base64
import getpass
import oqs

from Crypto.Cipher import AES
from Crypto.Protocol.KDF import scrypt
from Crypto.Random import get_random_bytes

KEY_DIR = os.path.join(PROJECT_DIR, "secure_updates")
VAULT_PATH = os.path.join(KEY_DIR, "healthcare_fl_key_vault.json")
PUBLIC_REGISTRY_PATH = os.path.join(KEY_DIR, "public_key_registry.json")

os.makedirs(KEY_DIR, exist_ok=True)

if os.path.exists(VAULT_PATH):
    raise FileExistsError(
        "A key vault already exists. Do not overwrite existing identities."
    )

password = getpass.getpass("Create a strong key-vault password: ")
confirm_password = getpass.getpass("Confirm key-vault password: ")

if len(password) < 12:
    raise ValueError("Use a password with at least 12 characters.")

if password != confirm_password:
    raise ValueError("Passwords do not match.")

def encode_key(key):
    return base64.b64encode(key).decode("ascii")

# Generate central server Kyber512 identity
with oqs.KeyEncapsulation("Kyber512") as server_kem:
    server_public_key = server_kem.generate_keypair()
    server_secret_key = server_kem.export_secret_key()

# Generate 10 hospital Falcon-512 identities
hospital_private_keys = {}
hospital_public_keys = {}

for client_id in range(NUM_CLIENTS):

    hospital_id = f"hospital_{client_id}"

    with oqs.Signature("Falcon-512") as signer:
        public_key = signer.generate_keypair()
        secret_key = signer.export_secret_key()

    hospital_private_keys[hospital_id] = encode_key(secret_key)
    hospital_public_keys[hospital_id] = encode_key(public_key)

# Build private vault contents
private_data = {
    "protocol_version": "1.0",
    "server": {
        "algorithm": "Kyber512",
        "public_key": encode_key(server_public_key),
        "secret_key": encode_key(server_secret_key)
    },
    "hospitals": {
        hospital_id: {
            "algorithm": "Falcon-512",
            "public_key": hospital_public_keys[hospital_id],
            "secret_key": hospital_private_keys[hospital_id]
        }
        for hospital_id in hospital_private_keys
    }
}

# Encrypt private data using scrypt + AES-256-GCM
salt = get_random_bytes(16)
nonce = get_random_bytes(12)

vault_key = scrypt(
    password.encode("utf-8"),
    salt,
    32,
    N=2**14,
    r=8,
    p=1
)

plaintext = json.dumps(
    private_data,
    separators=(",", ":")
).encode("utf-8")

cipher = AES.new(vault_key, AES.MODE_GCM, nonce=nonce)
ciphertext, auth_tag = cipher.encrypt_and_digest(plaintext)

vault = {
    "format": "Healthcare-FL-Encrypted-Key-Vault-v1",
    "kdf": "scrypt",
    "cipher": "AES-256-GCM",
    "salt": encode_key(salt),
    "nonce": encode_key(nonce),
    "ciphertext": encode_key(ciphertext),
    "auth_tag": encode_key(auth_tag)
}

with open(VAULT_PATH, "w") as f:
    json.dump(vault, f, indent=2)

# Save public keys separately for server registration
public_registry = {
    "protocol_version": "1.0",
    "server": {
        "algorithm": "Kyber512",
        "public_key": encode_key(server_public_key)
    },
    "hospitals": {
        hospital_id: {
            "algorithm": "Falcon-512",
            "public_key": public_key
        }
        for hospital_id, public_key in hospital_public_keys.items()
    }
}

with open(PUBLIC_REGISTRY_PATH, "w") as f:
    json.dump(public_registry, f, indent=2)

print("=" * 60)
print("CRYPTOGRAPHIC KEY REGISTRY CREATED")
print("=" * 60)
print("Hospital identities:", len(hospital_private_keys))
print("Server KEM algorithm: Kyber512")
print("Hospital signature algorithm: Falcon-512")
print("Vault encryption: AES-256-GCM")
print("Key derivation: scrypt")
print("Encrypted vault:", VAULT_PATH)
print("Public registry:", PUBLIC_REGISTRY_PATH)

print("\nPrivate keys are encrypted at rest.")
print("Never upload the private vault to GitHub.")

del password, confirm_password, vault_key, private_data, plaintext

print("\nKEY PROVISIONING: SUCCESS")


# %% Cell 88
# STEP 13.40: RESTORE ENCRYPTED CRYPTOGRAPHIC KEY VAULT

import os
import json
import base64
import getpass
import oqs

from Crypto.Cipher import AES
from Crypto.Protocol.KDF import scrypt

with open(VAULT_PATH, "r") as f:
    vault = json.load(f)

password = getpass.getpass("Enter your key-vault password: ")

salt = base64.b64decode(vault["salt"])
nonce = base64.b64decode(vault["nonce"])
ciphertext = base64.b64decode(vault["ciphertext"])
auth_tag = base64.b64decode(vault["auth_tag"])

vault_key = scrypt(
    password.encode("utf-8"),
    salt,
    32,
    N=2**14,
    r=8,
    p=1
)

cipher = AES.new(
    vault_key,
    AES.MODE_GCM,
    nonce=nonce
)

plaintext = cipher.decrypt_and_verify(ciphertext, auth_tag)
private_data = json.loads(plaintext)

# Restore server keys
server_public_key = base64.b64decode(
    private_data["server"]["public_key"]
)

server_secret_key = base64.b64decode(
    private_data["server"]["secret_key"]
)

# Restore hospital keys
hospital_public_keys = {}
hospital_private_keys = {}

for hospital_id, keys in private_data["hospitals"].items():

    hospital_public_keys[hospital_id] = base64.b64decode(
        keys["public_key"]
    )

    hospital_private_keys[hospital_id] = base64.b64decode(
        keys["secret_key"]
    )

# Verify all hospital signing identities
for hospital_id in hospital_private_keys:

    test_message = f"Identity verification: {hospital_id}".encode()

    with oqs.Signature(
        "Falcon-512",
        secret_key=hospital_private_keys[hospital_id]
    ) as signer:

        signature = signer.sign(test_message)

    with oqs.Signature("Falcon-512") as verifier:

        verified = verifier.verify(
            test_message,
            signature,
            hospital_public_keys[hospital_id]
        )

    assert verified, f"Identity verification failed: {hospital_id}"

# Verify central server Kyber identity
with oqs.KeyEncapsulation(
    "Kyber512",
    secret_key=server_secret_key
) as server_kem:

    test_ciphertext, sender_secret = oqs.KeyEncapsulation(
        "Kyber512"
    ).encap_secret(server_public_key)

    receiver_secret = server_kem.decap_secret(test_ciphertext)

assert sender_secret == receiver_secret

print("=" * 60)
print("KEY VAULT RESTORATION VERIFIED")
print("=" * 60)

print("Hospital identities restored:", len(hospital_private_keys))
print("Falcon signatures verified:", len(hospital_private_keys))
print("Central server Kyber key verified:", True)
print("Server public key size:", len(server_public_key))

print("\nKEY VAULT RESTORATION: SUCCESS")

del password, vault_key, plaintext, private_data


# %% Cell 89
# STEP 13.41: INSPECT REMAINING COMMUNICATION MODULE

import inspect
import secure_communication

source_path = secure_communication.__file__

with open(source_path, "r", encoding="utf-8") as f:
    source_lines = f.readlines()

print("=" * 65)
print("BINARY COMMUNICATION IMPLEMENTATION")
print("=" * 65)

for line_number, line in enumerate(source_lines, start=1):
    if line_number > 120:
        print(f"{line_number:03}: {line}", end="")

print("\n" + "=" * 65)
print("TOTAL MODULE LINES:", len(source_lines))


# %% Cell 90
# STEP 13.42: INSPECT CRYPTOGRAPHIC CONSTRUCTORS

with open(secure_communication.__file__, "r", encoding="utf-8") as f:
    lines = f.readlines()

print("=" * 60)
print("HOSPITAL SENDER CONSTRUCTOR")
print("=" * 60)

for i in range(37, 48):
    print(f"{i + 1:03}: {lines[i]}", end="")

print("\n" + "=" * 60)
print("CENTRAL SERVER RECEIVER CONSTRUCTOR")
print("=" * 60)

for i in range(107, 122):
    print(f"{i + 1:03}: {lines[i]}", end="")
