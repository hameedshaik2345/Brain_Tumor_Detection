# Extracted from FL_Training_Final (3).ipynb, zero-based cells 33–44.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 33

# ============================================
# STEP 4: CHECK CRYPTOGRAPHIC DEPENDENCIES
# ============================================

import importlib.util
import platform

print("SYSTEM INFORMATION")
print("-" * 40)
print("Architecture:", platform.machine())
print("Python:", platform.python_version())

print("\nCRYPTOGRAPHIC LIBRARY CHECK")
print("-" * 40)

libraries = {
    "Open Quantum Safe (OQS)": "oqs",
    "PyCryptodome": "Crypto",
    "NumPy": "numpy"
}

for name, module in libraries.items():
    available = importlib.util.find_spec(module) is not None
    print(f"{name}: {'AVAILABLE' if available else 'NOT INSTALLED'}")

print("\nDependency check completed.")


# %% Cell 34

# ============================================
# STEP 5: INSTALL CRYPTOGRAPHIC DEPENDENCIES
# ============================================

import subprocess
import sys

# Install native build dependencies
subprocess.run(
    [
        "apt-get", "update", "-qq"
    ],
    check=True
)

subprocess.run(
    [
        "apt-get", "install", "-y", "-qq",
        "build-essential",
        "cmake",
        "ninja-build",
        "libssl-dev",
        "git"
    ],
    check=True
)

# Install Python packages
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "pycryptodome",
    "liboqs-python==0.16.0.2"
])

print("Cryptographic dependencies installed.")
print("Next: verify OQS algorithm availability.")


# %% Cell 35
# STEP 6: VERIFY CRYPTOGRAPHIC ALGORITHM AVAILABILITY

import oqs
from Crypto.Cipher import AES

kem_algorithms = oqs.get_enabled_kem_mechanisms()
signature_algorithms = oqs.get_enabled_sig_mechanisms()

print("=" * 65)
print("CRYPTOGRAPHIC ALGORITHM VERIFICATION")
print("=" * 65)

print("\nKEM ALGORITHMS:")
for algorithm in kem_algorithms:
    if "Kyber" in algorithm or "ML-KEM" in algorithm:
        print("  ", algorithm)

print("\nSIGNATURE ALGORITHMS:")
for algorithm in signature_algorithms:
    if "Falcon" in algorithm:
        print("  ", algorithm)

print("\nPAPER ALGORITHM AVAILABILITY:")
print("Kyber512:", "Kyber512" in kem_algorithms)
print("ML-KEM-512:", "ML-KEM-512" in kem_algorithms)
print("Falcon-512:", "Falcon-512" in signature_algorithms)

print("\nAES-GCM:", AES.MODE_GCM)

print("\nTotal KEM algorithms:", len(kem_algorithms))
print("Total signature algorithms:", len(signature_algorithms))
print("=" * 65)


# %% Cell 36
# STEP 7: TEST KYBER512 KEY GENERATION

import oqs

with oqs.KeyEncapsulation("Kyber512") as receiver:
    public_key = receiver.generate_keypair()

    print("Kyber512 key pair generated successfully")
    print("Public key size:", len(public_key), "bytes")

print("Kyber512 initialization: SUCCESS")


# %% Cell 37
# STEP 8: TEST KYBER512 SHARED SECRET ESTABLISHMENT

import oqs

with oqs.KeyEncapsulation("Kyber512") as receiver:

    # Receiver generates its key pair
    public_key = receiver.generate_keypair()

    # Sender encapsulates a shared secret using receiver's public key
    with oqs.KeyEncapsulation("Kyber512") as sender:

        ciphertext, sender_secret = sender.encap_secret(public_key)

    # Receiver decapsulates using its private key
    receiver_secret = receiver.decap_secret(ciphertext)

    print("Ciphertext size:", len(ciphertext), "bytes")
    print("Sender shared secret size:", len(sender_secret), "bytes")
    print("Receiver shared secret size:", len(receiver_secret), "bytes")

    print("\nShared secrets match:", sender_secret == receiver_secret)

    assert sender_secret == receiver_secret, "Shared secret mismatch!"

    print("Kyber512 encapsulation and decapsulation: SUCCESS")


# %% Cell 38
# STEP 9: TEST FALCON-512 DIGITAL SIGNATURE

import oqs

message = b"Secure healthcare model update from Hospital A"

with oqs.Signature("Falcon-512") as signer:

    # Generate signing key pair
    public_key = signer.generate_keypair()

    # Sign the message
    signature = signer.sign(message)

    print("Falcon-512 key pair generated")
    print("Public key size:", len(public_key), "bytes")
    print("Signature size:", len(signature), "bytes")

    # Verify the signature
    with oqs.Signature("Falcon-512") as verifier:
        is_valid = verifier.verify(message, signature, public_key)

    print("\nSignature valid:", is_valid)

    assert is_valid, "Signature verification failed!"

    print("Falcon-512 signing and verification: SUCCESS")


# %% Cell 39
# STEP 10: TEST AES-256-GCM ENCRYPTION AND DECRYPTION

import os
from Crypto.Cipher import AES

# Generate a 256-bit encryption key
session_key = os.urandom(32)

# Sample healthcare FL update message
plaintext = b"Hospital A: Secure federated learning model update"

# Generate a unique 12-byte nonce
nonce = os.urandom(12)

# Encrypt
encryptor = AES.new(session_key, AES.MODE_GCM, nonce=nonce)
ciphertext, auth_tag = encryptor.encrypt_and_digest(plaintext)

# Decrypt and authenticate
decryptor = AES.new(session_key, AES.MODE_GCM, nonce=nonce)
decrypted_data = decryptor.decrypt_and_verify(ciphertext, auth_tag)

print("Session key size:", len(session_key), "bytes")
print("Nonce size:", len(nonce), "bytes")
print("Ciphertext size:", len(ciphertext), "bytes")
print("Authentication tag size:", len(auth_tag), "bytes")

print("\nOriginal message:", plaintext.decode())
print("Decrypted message:", decrypted_data.decode())
print("Messages match:", plaintext == decrypted_data)

assert plaintext == decrypted_data

print("\nAES-256-GCM encryption and decryption: SUCCESS")


# %% Cell 40
# STEP 11.1: INITIALIZE SECURE COMMUNICATION ENVIRONMENT

import os
import json
import oqs

from Crypto.Cipher import AES
from Crypto.Protocol.KDF import HKDF
from Crypto.Hash import SHA256

# Central server: Kyber512 key pair
server_kem = oqs.KeyEncapsulation("Kyber512")
server_kem_public_key = server_kem.generate_keypair()

# Hospital identity: Falcon-512 signing key pair
hospital_signer = oqs.Signature("Falcon-512")
hospital_public_key = hospital_signer.generate_keypair()

# Communication metadata
HOSPITAL_ID = "hospital_A"
SERVER_ID = "central_server"
PROTOCOL_VERSION = "1.0"

print("=" * 60)
print("SECURE COMMUNICATION ENVIRONMENT INITIALIZED")
print("=" * 60)

print("Hospital ID:", HOSPITAL_ID)
print("Server ID:", SERVER_ID)
print("Kyber512 public key:", len(server_kem_public_key), "bytes")
print("Falcon-512 public key:", len(hospital_public_key), "bytes")
print("Protocol version:", PROTOCOL_VERSION)

print("\nInitialization: SUCCESS")


# %% Cell 41
# STEP 11.2: HOSPITAL-SIDE SECURE MODEL UPDATE CREATION

import os
import json
import base64

from Crypto.Cipher import AES
from Crypto.Protocol.KDF import HKDF
from Crypto.Hash import SHA256

# Sample model update (demonstration payload)
model_update = {
    "hospital_id": HOSPITAL_ID,
    "model_id": "brain-tumor-resnet18",
    "model_version": "global_round_10",
    "round": 11,
    "sample_count": 450,
    "update": [0.125, -0.032, 0.087, 0.214]
}

# Serialize model update
plaintext = json.dumps(
    model_update,
    sort_keys=True,
    separators=(",", ":")
).encode("utf-8")

# Kyber512: Establish shared secret
with oqs.KeyEncapsulation("Kyber512") as sender:
    kem_ciphertext, shared_secret = sender.encap_secret(
        server_kem_public_key
    )

# Derive AES-256 session key
session_key = HKDF(
    shared_secret,
    32,
    salt=None,
    hashmod=SHA256,
    context=b"Healthcare-FL-Model-Update-v1"
)

# AES-256-GCM encryption
nonce = os.urandom(12)

encryptor = AES.new(
    session_key,
    AES.MODE_GCM,
    nonce=nonce
)

encryptor.update(HOSPITAL_ID.encode("utf-8"))

ciphertext, auth_tag = encryptor.encrypt_and_digest(plaintext)

# Construct canonical packet
packet = {
    "protocol_version": PROTOCOL_VERSION,
    "hospital_id": HOSPITAL_ID,
    "server_id": SERVER_ID,
    "kem_algorithm": "Kyber512",
    "signature_algorithm": "Falcon-512",
    "encryption_algorithm": "AES-256-GCM",
    "kem_ciphertext": base64.b64encode(kem_ciphertext).decode("ascii"),
    "nonce": base64.b64encode(nonce).decode("ascii"),
    "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
    "auth_tag": base64.b64encode(auth_tag).decode("ascii")
}

canonical_packet = json.dumps(
    packet,
    sort_keys=True,
    separators=(",", ":")
).encode("utf-8")

# Falcon-512: Sign the encrypted packet
signature = hospital_signer.sign(canonical_packet)

packet["signature"] = base64.b64encode(signature).decode("ascii")

print("=" * 60)
print("HOSPITAL MODEL UPDATE SECURED")
print("=" * 60)

print("Hospital:", HOSPITAL_ID)
print("Plaintext size:", len(plaintext), "bytes")
print("Encrypted payload size:", len(ciphertext), "bytes")
print("Kyber ciphertext size:", len(kem_ciphertext), "bytes")
print("AES-GCM nonce size:", len(nonce), "bytes")
print("Falcon signature size:", len(signature), "bytes")
print("Packet fields:", list(packet.keys()))

print("\nSecure packet creation: SUCCESS")


# %% Cell 42
# STEP 11.3: CENTRAL SERVER-SIDE PACKET VERIFICATION

import base64
import json
import oqs

# Extract signature
received_signature = base64.b64decode(packet["signature"])

# Reconstruct packet without signature
received_unsigned_packet = {
    key: value
    for key, value in packet.items()
    if key != "signature"
}

received_canonical_packet = json.dumps(
    received_unsigned_packet,
    sort_keys=True,
    separators=(",", ":")
).encode("utf-8")

# Verify sender's Falcon-512 signature
with oqs.Signature("Falcon-512") as verifier:
    signature_valid = verifier.verify(
        received_canonical_packet,
        received_signature,
        hospital_public_key
    )

print("=" * 60)
print("CENTRAL SERVER: PACKET VERIFICATION")
print("=" * 60)

print("Received from:", packet["hospital_id"])
print("Protocol version:", packet["protocol_version"])
print("Signature valid:", signature_valid)

assert signature_valid, "Invalid signature! Packet rejected."

print("\nPacket authenticity verified.")
print("Central server accepted the signed packet.")


# %% Cell 43
# STEP 11.4: CENTRAL SERVER SESSION KEY RECOVERY

import base64
from Crypto.Protocol.KDF import HKDF
from Crypto.Hash import SHA256

# Decode Kyber ciphertext
received_kem_ciphertext = base64.b64decode(
    packet["kem_ciphertext"]
)

# Server recovers the shared secret
recovered_shared_secret = server_kem.decap_secret(
    received_kem_ciphertext
)

# Derive AES-256 session key
server_session_key = HKDF(
    recovered_shared_secret,
    32,
    salt=None,
    hashmod=SHA256,
    context=b"Healthcare-FL-Model-Update-v1"
)

print("=" * 60)
print("CENTRAL SERVER: SESSION KEY RECOVERY")
print("=" * 60)

print("Recovered shared secret size:",
      len(recovered_shared_secret), "bytes")

print("Recovered AES key size:",
      len(server_session_key), "bytes")

print("Sender and receiver keys match:",
      session_key == server_session_key)

assert session_key == server_session_key, "Session key mismatch!"

print("\nKyber512 decapsulation: SUCCESS")
print("AES session key recovery: SUCCESS")


# %% Cell 44
# STEP 11.5: CENTRAL SERVER DECRYPTS MODEL UPDATE

import base64
import json
from Crypto.Cipher import AES

# Extract encrypted packet components
received_nonce = base64.b64decode(packet["nonce"])
received_ciphertext = base64.b64decode(packet["ciphertext"])
received_auth_tag = base64.b64decode(packet["auth_tag"])

# Initialize AES-256-GCM decryption
decryptor = AES.new(
    server_session_key,
    AES.MODE_GCM,
    nonce=received_nonce
)

# Authenticate hospital identity
decryptor.update(packet["hospital_id"].encode("utf-8"))

# Decrypt and verify integrity
decrypted_plaintext = decryptor.decrypt_and_verify(
    received_ciphertext,
    received_auth_tag
)

# Recover original model update
recovered_update = json.loads(
    decrypted_plaintext.decode("utf-8")
)

print("=" * 60)
print("CENTRAL SERVER: MODEL UPDATE DECRYPTION")
print("=" * 60)

print("Authentication: SUCCESS")
print("Hospital ID:", recovered_update["hospital_id"])
print("Model ID:", recovered_update["model_id"])
print("Model version:", recovered_update["model_version"])
print("Training round:", recovered_update["round"])
print("Sample count:", recovered_update["sample_count"])
print("Recovered update:", recovered_update["update"])

print("\nAES-256-GCM decryption: SUCCESS")
print("Model update recovered successfully.")
