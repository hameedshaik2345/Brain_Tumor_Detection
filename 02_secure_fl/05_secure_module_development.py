# Extracted from FL_Training_Final (3).ipynb, zero-based cells 45–62.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 45
# STEP 12.1: PREPARE SECURE UPDATE MODULE

import os

SECURE_DIR = os.path.join(PROJECT_DIR, "secure_updates")
os.makedirs(SECURE_DIR, exist_ok=True)

SECURE_MODULE_PATH = os.path.join(
    SECURE_DIR,
    "secure_communication.py"
)

print("Secure update directory:", SECURE_DIR)
print("Module destination:", SECURE_MODULE_PATH)
print("Directory ready:", os.path.isdir(SECURE_DIR))


# %% Cell 46
# STEP 12.2: CREATE REUSABLE SECURE COMMUNICATION MODULE

secure_module_code = r'''
import os
import json
import base64
import oqs

from Crypto.Cipher import AES
from Crypto.Protocol.KDF import HKDF
from Crypto.Hash import SHA256


PROTOCOL_VERSION = "1.0"
KEM_ALGORITHM = "Kyber512"
SIGNATURE_ALGORITHM = "Falcon-512"
ENCRYPTION_ALGORITHM = "AES-256-GCM"

HKDF_CONTEXT = b"Healthcare-FL-Model-Update-v1"


def derive_session_key(shared_secret):
    return HKDF(
        shared_secret,
        32,
        salt=None,
        hashmod=SHA256,
        context=HKDF_CONTEXT
    )


def canonical_json(data):
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")


class HospitalSender:

    def __init__(self, hospital_id, server_public_key):
        self.hospital_id = hospital_id
        self.server_public_key = server_public_key

        self.signer = oqs.Signature(SIGNATURE_ALGORITHM)
        self.signing_public_key = self.signer.generate_keypair()

    def create_packet(self, model_update):

        if model_update.get("hospital_id") != self.hospital_id:
            raise ValueError("Hospital identity mismatch")

        # Establish shared secret using Kyber512
        with oqs.KeyEncapsulation(KEM_ALGORITHM) as kem:
            kem_ciphertext, shared_secret = kem.encap_secret(
                self.server_public_key
            )

        # Derive AES-256 session key
        session_key = derive_session_key(shared_secret)

        # Serialize model update
        plaintext = canonical_json(model_update)

        # Encrypt using AES-256-GCM
        nonce = os.urandom(12)

        encryptor = AES.new(
            session_key,
            AES.MODE_GCM,
            nonce=nonce
        )

        encryptor.update(self.hospital_id.encode("utf-8"))

        ciphertext, auth_tag = encryptor.encrypt_and_digest(
            plaintext
        )

        # Construct unsigned packet
        packet = {
            "protocol_version": PROTOCOL_VERSION,
            "hospital_id": self.hospital_id,
            "kem_algorithm": KEM_ALGORITHM,
            "signature_algorithm": SIGNATURE_ALGORITHM,
            "encryption_algorithm": ENCRYPTION_ALGORITHM,
            "kem_ciphertext": base64.b64encode(
                kem_ciphertext
            ).decode("ascii"),
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(
                ciphertext
            ).decode("ascii"),
            "auth_tag": base64.b64encode(
                auth_tag
            ).decode("ascii")
        }

        # Sign canonical packet
        signature = self.signer.sign(canonical_json(packet))

        packet["signature"] = base64.b64encode(
            signature
        ).decode("ascii")

        return packet


class CentralServerReceiver:

    def __init__(self, hospital_public_keys):

        # Generate server Kyber512 key pair
        self.kem = oqs.KeyEncapsulation(KEM_ALGORITHM)
        self.public_key = self.kem.generate_keypair()

        # Trusted hospital signing public keys
        self.hospital_public_keys = hospital_public_keys

    def receive_packet(self, packet):

        hospital_id = packet["hospital_id"]

        if hospital_id not in self.hospital_public_keys:
            raise ValueError("Unregistered hospital")

        if packet["protocol_version"] != PROTOCOL_VERSION:
            raise ValueError("Unsupported protocol version")

        if packet["kem_algorithm"] != KEM_ALGORITHM:
            raise ValueError("Unexpected KEM algorithm")

        if packet["signature_algorithm"] != SIGNATURE_ALGORITHM:
            raise ValueError("Unexpected signature algorithm")

        if packet["encryption_algorithm"] != ENCRYPTION_ALGORITHM:
            raise ValueError("Unexpected encryption algorithm")

        # Reconstruct unsigned packet
        unsigned_packet = {
            key: value
            for key, value in packet.items()
            if key != "signature"
        }

        # Verify Falcon-512 signature before decryption
        signature = base64.b64decode(
            packet["signature"],
            validate=True
        )

        with oqs.Signature(SIGNATURE_ALGORITHM) as verifier:

            signature_valid = verifier.verify(
                canonical_json(unsigned_packet),
                signature,
                self.hospital_public_keys[hospital_id]
            )

        if not signature_valid:
            raise ValueError("Invalid digital signature")

        # Recover Kyber512 shared secret
        kem_ciphertext = base64.b64decode(
            packet["kem_ciphertext"],
            validate=True
        )

        shared_secret = self.kem.decap_secret(kem_ciphertext)

        # Derive AES session key
        session_key = derive_session_key(shared_secret)

        # Decode encrypted components
        nonce = base64.b64decode(
            packet["nonce"],
            validate=True
        )

        ciphertext = base64.b64decode(
            packet["ciphertext"],
            validate=True
        )

        auth_tag = base64.b64decode(
            packet["auth_tag"],
            validate=True
        )

        if len(nonce) != 12 or len(auth_tag) != 16:
            raise ValueError("Invalid AES-GCM parameters")

        # Authenticate and decrypt
        decryptor = AES.new(
            session_key,
            AES.MODE_GCM,
            nonce=nonce
        )

        decryptor.update(hospital_id.encode("utf-8"))

        plaintext = decryptor.decrypt_and_verify(
            ciphertext,
            auth_tag
        )

        recovered_update = json.loads(
            plaintext.decode("utf-8")
        )

        if recovered_update.get("hospital_id") != hospital_id:
            raise ValueError("Recovered hospital identity mismatch")

        return recovered_update
'''

with open(SECURE_MODULE_PATH, "w", encoding="utf-8") as file:
    file.write(secure_module_code)

print("SECURE COMMUNICATION MODULE CREATED")
print("File:", SECURE_MODULE_PATH)
print("File size:", os.path.getsize(SECURE_MODULE_PATH), "bytes")


# %% Cell 47
# STEP 12.3: IMPORT SAVED SECURE COMMUNICATION MODULE

import sys
import os
import importlib

sys.path.insert(0, SECURE_DIR)

import secure_communication

importlib.reload(secure_communication)

print("=" * 60)
print("SECURE COMMUNICATION MODULE IMPORT TEST")
print("=" * 60)

print("Module imported successfully")
print("Module location:", secure_communication.__file__)

print("\nAvailable components:")
print("- HospitalSender")
print("- CentralServerReceiver")
print("- derive_session_key")
print("- canonical_json")

print("\nModule import: SUCCESS")


# %% Cell 48
# STEP 12.4: INDEPENDENT END-TO-END MODULE TEST

from secure_communication import (
    HospitalSender,
    CentralServerReceiver
)

# Initialize central server
server = CentralServerReceiver(hospital_public_keys={})

# Initialize Hospital A
hospital = HospitalSender(
    hospital_id="hospital_A",
    server_public_key=server.public_key
)

# Register hospital's public signing key
server.hospital_public_keys["hospital_A"] = (
    hospital.signing_public_key
)

# Sample model update
original_update = {
    "hospital_id": "hospital_A",
    "model_id": "brain-tumor-resnet18",
    "model_version": "global_round_10",
    "round": 11,
    "sample_count": 450,
    "update": [0.125, -0.032, 0.087, 0.214]
}

# Hospital creates encrypted and signed packet
secure_packet = hospital.create_packet(original_update)

# Central server verifies and decrypts packet
recovered_update = server.receive_packet(secure_packet)

# Validate recovered payload
print("=" * 60)
print("INDEPENDENT SECURE COMMUNICATION TEST")
print("=" * 60)

print("Packet created:", secure_packet is not None)
print("Hospital:", recovered_update["hospital_id"])
print("Model:", recovered_update["model_id"])
print("Round:", recovered_update["round"])
print("Recovered update:", recovered_update["update"])

print("\nOriginal and recovered payloads match:",
      original_update == recovered_update)

assert original_update == recovered_update

print("\nEND-TO-END MODULE TEST: SUCCESS")


# %% Cell 49
# STEP 13.1: INSPECT EXISTING FEDERATED LEARNING ARTIFACTS

import os

print("=" * 70)
print("EXISTING FEDERATED LEARNING PROJECT AUDIT")
print("=" * 70)

folders_to_check = [
    "checkpoints",
    "results",
    "manifests",
    "models",
    "centralized_fl",
    "secure_updates"
]

for folder in folders_to_check:
    folder_path = os.path.join(PROJECT_DIR, folder)

    print(f"\n[{folder.upper()}]")

    if not os.path.exists(folder_path):
        print("Directory not found")
        continue

    for filename in sorted(os.listdir(folder_path)):
        file_path = os.path.join(folder_path, filename)

        if os.path.isfile(file_path):
            size_kb = os.path.getsize(file_path) / 1024
            print(f"  {filename} ({size_kb:.2f} KB)")
        else:
            print(f"  {filename}/")

print("\n" + "=" * 70)
print("FLOWER ARTIFACT AUDIT COMPLETED")


# %% Cell 50
# STEP 13.2: SEARCH FOR EXISTING FLOWER SOURCE FILES

import os

search_extensions = (".py", ".ipynb", ".yaml", ".yml", ".json")

print("=" * 65)
print("SEARCHING PROJECT FOR FLOWER IMPLEMENTATION")
print("=" * 65)

for root, dirs, files in os.walk(PROJECT_DIR):

    dirs[:] = [
        d for d in dirs
        if d not in ["__pycache__", ".git"]
    ]

    for filename in files:
        if filename.endswith(search_extensions):
            filepath = os.path.join(root, filename)

            print(filepath)

print("\nSource-file search completed.")


# %% Cell 51
# STEP 13.3: SEARCH GOOGLE DRIVE FOR COLAB NOTEBOOKS

import os

drive_root = "/content/drive/MyDrive"
notebooks_found = []

for root, dirs, files in os.walk(drive_root):

    dirs[:] = [
        d for d in dirs
        if d not in [".Trash", ".ipynb_checkpoints", "__pycache__"]
        and not d.startswith(".")
    ]

    for filename in files:
        if filename.endswith(".ipynb"):
            notebooks_found.append(os.path.join(root, filename))

print("=" * 65)
print("GOOGLE DRIVE NOTEBOOK SEARCH")
print("=" * 65)

if notebooks_found:
    for index, path in enumerate(notebooks_found, 1):
        print(f"{index}. {path}")
else:
    print("No Colab notebooks found in MyDrive.")

print("\nTotal notebooks found:", len(notebooks_found))


# %% Cell 52
# STEP 13.5: EXTRACT ORIGINAL FINAL FLOWER IMPLEMENTATION

import json
import os

NOTEBOOK_PATH = (
    "/content/drive/MyDrive/Colab Notebooks/"
    "FL_Training_Final.ipynb"
)

with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
    notebook_data = json.load(f)

target_cells = [20, 21, 22, 23, 24, 26]

for index in target_cells:

    cell = notebook_data["cells"][index]

    if cell["cell_type"] != "code":
        continue

    source = "".join(cell["source"])

    print("\n" + "=" * 75)
    print(f"ORIGINAL NOTEBOOK CELL {index}")
    print("=" * 75)
    print(source)


# %% Cell 53
# RESTORE FLOWER ENVIRONMENT

import sys
import subprocess

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "flwr[simulation]==1.42.0",
    "ray==2.55.1"
])

print("Flower and Ray installation completed.")


# %% Cell 54
# STEP 13.6: FLOWER INTEGRATION ENVIRONMENT AUDIT

import flwr as fl
import torch
import inspect

print("=" * 65)
print("FLOWER SECURE INTEGRATION ENVIRONMENT")
print("=" * 65)

print("\nFlower version:", fl.__version__)
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

print("\nFlower API availability:")

print("ClientApp:", hasattr(fl.client, "ClientApp"))
print("ServerApp:", hasattr(fl.server, "ServerApp"))
print("FedAvg:", hasattr(fl.server.strategy, "FedAvg"))

print("\nFedAvg constructor:")
print(inspect.signature(fl.server.strategy.FedAvg))

print("\nRestored model:")
print("Architecture: ResNet18")
print("Parameter tensors:", len(model.state_dict()))
print("Total parameters:", sum(
    p.numel() for p in model.parameters()
))

print("\nSecure communication module:")
print("HospitalSender:", hasattr(
    secure_communication, "HospitalSender"
))
print("CentralServerReceiver:", hasattr(
    secure_communication, "CentralServerReceiver"
))

print("\nEnvironment audit completed.")


# %% Cell 55
# STEP 13.7: MODEL TENSOR SERIALIZATION AUDIT

import numpy as np

state_dict = model.state_dict()

print("=" * 65)
print("MODEL TENSOR SERIALIZATION AUDIT")
print("=" * 65)

print("Total tensors:", len(state_dict))
print("Total parameters:", sum(p.numel() for p in model.parameters()))

for name, tensor in list(state_dict.items())[:5]:
    print(
        f"{name}: shape={tuple(tensor.shape)}, "
        f"dtype={tensor.dtype}"
    )

print("\nAll tensors are accessible:", len(state_dict) == 122)
print("Model is in evaluation mode:", not model.training)

print("\nSerialization audit completed.")


# %% Cell 56
# STEP 13.8: SERIALIZE COMPLETE MODEL STATE

import io
import numpy as np

# Convert PyTorch state_dict tensors into NumPy arrays
model_arrays = {
    name: tensor.detach().cpu().numpy()
    for name, tensor in model.state_dict().items()
}

# Serialize all tensors into a compressed NPZ archive
buffer = io.BytesIO()

np.savez_compressed(buffer, **model_arrays)

model_payload = buffer.getvalue()

print("=" * 65)
print("MODEL SERIALIZATION RESULTS")
print("=" * 65)

print("Original tensor count:", len(model_arrays))
print("Serialized payload size:", len(model_payload), "bytes")
print("Serialized payload size:", round(len(model_payload) / (1024**2), 2), "MB")
print("Serialization successful:", len(model_payload) > 0)


# %% Cell 57
# STEP 13.9: VERIFY MODEL SERIALIZATION INTEGRITY

buffer.seek(0)

with np.load(buffer, allow_pickle=False) as archive:
    restored_arrays = {
        name: archive[name]
        for name in archive.files
    }

assert set(model_arrays.keys()) == set(restored_arrays.keys())

all_tensors_match = all(
    np.array_equal(model_arrays[name], restored_arrays[name])
    for name in model_arrays
)

print("=" * 65)
print("MODEL SERIALIZATION INTEGRITY CHECK")
print("=" * 65)

print("Original tensors:", len(model_arrays))
print("Restored tensors:", len(restored_arrays))
print("Tensor names preserved:", set(model_arrays) == set(restored_arrays))
print("All tensor values match:", all_tensors_match)

assert all_tensors_match, "Serialization integrity verification failed!"

print("\nINTEGRITY VERIFICATION: PASSED")


# %% Cell 58
# STEP 13.10: INSPECT SECURE COMMUNICATION MODULE

import inspect
import secure_communication

print("=" * 65)
print("SECURE COMMUNICATION MODULE")
print("=" * 65)

print("Module path:", secure_communication.__file__)

print("\nHospitalSender methods:")
for name, method in inspect.getmembers(
    secure_communication.HospitalSender,
    predicate=inspect.isfunction
):
    print(name, inspect.signature(method))

print("\nCentralServerReceiver methods:")
for name, method in inspect.getmembers(
    secure_communication.CentralServerReceiver,
    predicate=inspect.isfunction
):
    print(name, inspect.signature(method))

print("\nInspection completed.")


# %% Cell 59
# STEP 13.11: REVIEW EXISTING CRYPTOGRAPHIC IMPLEMENTATION

import inspect
import secure_communication

print("=" * 65)
print("EXISTING SECURE COMMUNICATION SOURCE")
print("=" * 65)

print("\n--- HospitalSender ---")
print(inspect.getsource(secure_communication.HospitalSender))

print("\n--- CentralServerReceiver ---")
print(inspect.getsource(secure_communication.CentralServerReceiver))


# %% Cell 60
# STEP 13.12: EXTEND SECURE COMMUNICATION FOR BINARY MODEL PAYLOADS

module_path = secure_communication.__file__

binary_extension = '''

# ============================================================
# BINARY MODEL PAYLOAD ENCRYPTION EXTENSION
# ============================================================

def _create_binary_packet(self, payload, metadata):

    if not isinstance(payload, bytes):
        raise TypeError("Payload must be bytes")

    if not isinstance(metadata, dict):
        raise TypeError("Metadata must be a dictionary")

    if metadata.get("hospital_id") != self.hospital_id:
        raise ValueError("Hospital identity mismatch")

    if len(payload) > 100 * 1024 * 1024:
        raise ValueError("Payload exceeds 100 MB limit")

    with oqs.KeyEncapsulation(KEM_ALGORITHM) as kem:
        kem_ciphertext, shared_secret = kem.encap_secret(
            self.server_public_key
        )

    session_key = derive_session_key(shared_secret)

    nonce = os.urandom(12)

    aad = canonical_json({
        "hospital_id": self.hospital_id,
        "metadata": metadata
    })

    encryptor = AES.new(
        session_key,
        AES.MODE_GCM,
        nonce=nonce
    )

    encryptor.update(aad)

    ciphertext, auth_tag = encryptor.encrypt_and_digest(payload)

    packet = {
        "protocol_version": PROTOCOL_VERSION,
        "hospital_id": self.hospital_id,
        "kem_algorithm": KEM_ALGORITHM,
        "signature_algorithm": SIGNATURE_ALGORITHM,
        "encryption_algorithm": ENCRYPTION_ALGORITHM,
        "metadata": metadata,
        "kem_ciphertext": base64.b64encode(
            kem_ciphertext
        ).decode("ascii"),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(
            ciphertext
        ).decode("ascii"),
        "auth_tag": base64.b64encode(
            auth_tag
        ).decode("ascii")
    }

    signature = self.signer.sign(canonical_json(packet))

    packet["signature"] = base64.b64encode(
        signature
    ).decode("ascii")

    return packet


def _receive_binary_packet(self, packet):

    hospital_id = packet["hospital_id"]

    if hospital_id not in self.hospital_public_keys:
        raise ValueError("Unregistered hospital")

    if packet["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("Unsupported protocol version")

    if packet["kem_algorithm"] != KEM_ALGORITHM:
        raise ValueError("Unexpected KEM algorithm")

    if packet["signature_algorithm"] != SIGNATURE_ALGORITHM:
        raise ValueError("Unexpected signature algorithm")

    if packet["encryption_algorithm"] != ENCRYPTION_ALGORITHM:
        raise ValueError("Unexpected encryption algorithm")

    metadata = packet["metadata"]

    if not isinstance(metadata, dict):
        raise ValueError("Invalid packet metadata")

    if metadata.get("hospital_id") != hospital_id:
        raise ValueError("Metadata hospital identity mismatch")

    unsigned_packet = {
        key: value
        for key, value in packet.items()
        if key != "signature"
    }

    signature = base64.b64decode(
        packet["signature"],
        validate=True
    )

    with oqs.Signature(SIGNATURE_ALGORITHM) as verifier:

        signature_valid = verifier.verify(
            canonical_json(unsigned_packet),
            signature,
            self.hospital_public_keys[hospital_id]
        )

    if not signature_valid:
        raise ValueError("Invalid digital signature")

    kem_ciphertext = base64.b64decode(
        packet["kem_ciphertext"],
        validate=True
    )

    shared_secret = self.kem.decap_secret(kem_ciphertext)

    session_key = derive_session_key(shared_secret)

    nonce = base64.b64decode(
        packet["nonce"],
        validate=True
    )

    ciphertext = base64.b64decode(
        packet["ciphertext"],
        validate=True
    )

    auth_tag = base64.b64decode(
        packet["auth_tag"],
        validate=True
    )

    if len(nonce) != 12 or len(auth_tag) != 16:
        raise ValueError("Invalid AES-GCM parameters")

    aad = canonical_json({
        "hospital_id": hospital_id,
        "metadata": metadata
    })

    decryptor = AES.new(
        session_key,
        AES.MODE_GCM,
        nonce=nonce
    )

    decryptor.update(aad)

    plaintext = decryptor.decrypt_and_verify(
        ciphertext,
        auth_tag
    )

    return metadata, plaintext


HospitalSender.create_binary_packet = _create_binary_packet
CentralServerReceiver.receive_binary_packet = _receive_binary_packet

'''

with open(module_path, "a", encoding="utf-8") as module_file:
    module_file.write(binary_extension)

import importlib
import secure_communication

importlib.reload(secure_communication)

print("Binary encryption extension added successfully.")
print("HospitalSender.create_binary_packet:",
      hasattr(secure_communication.HospitalSender, "create_binary_packet"))
print("CentralServerReceiver.receive_binary_packet:",
      hasattr(secure_communication.CentralServerReceiver, "receive_binary_packet"))
print("Original JSON methods preserved:",
      hasattr(secure_communication.HospitalSender, "create_packet"),
      hasattr(secure_communication.CentralServerReceiver, "receive_packet"))


# %% Cell 61
# STEP 13.13: FULL MODEL PAYLOAD ENCRYPTION TEST

from secure_communication import (
    HospitalSender,
    CentralServerReceiver
)
import base64
import time

# Initialize server and hospital identities
server = CentralServerReceiver(hospital_public_keys={})

hospital = HospitalSender(
    hospital_id="hospital_A",
    server_public_key=server.public_key
)

# Register hospital's trusted Falcon public key
server.hospital_public_keys["hospital_A"] = (
    hospital.signing_public_key
)

# Attach model information to the packet
metadata = {
    "hospital_id": "hospital_A",
    "model_id": "brain-tumor-resnet18",
    "model_version": "global_round_10",
    "round": 11,
    "payload_format": "NPZ",
    "tensor_count": len(model_arrays)
}

print("Encrypting complete model payload...")

start_time = time.time()

encrypted_packet = hospital.create_binary_packet(
    model_payload,
    metadata
)

encryption_time = time.time() - start_time

print("Encryption completed.")
print("Decrypting at central server...")

start_time = time.time()

recovered_metadata, recovered_payload = (
    server.receive_binary_packet(encrypted_packet)
)

decryption_time = time.time() - start_time

print("\n" + "=" * 65)
print("FULL MODEL SECURE TRANSMISSION RESULTS")
print("=" * 65)

print("Original payload size:", len(model_payload), "bytes")
print("Encrypted ciphertext size:",
      len(base64.b64decode(encrypted_packet["ciphertext"])), "bytes")
print("Encryption time:", round(encryption_time, 2), "seconds")
print("Decryption time:", round(decryption_time, 2), "seconds")
print("Hospital identity:", recovered_metadata["hospital_id"])
print("Model version:", recovered_metadata["model_version"])
print("Tensor count:", recovered_metadata["tensor_count"])
print("Payload integrity:", recovered_payload == model_payload)

assert recovered_payload == model_payload
assert recovered_metadata == metadata

print("\nFULL MODEL ENCRYPTION-DECRYPTION: SUCCESS")


# %% Cell 62
# STEP 13.14: RECONSTRUCT MODEL FROM DECRYPTED PAYLOAD

import io
import numpy as np

recovered_buffer = io.BytesIO(recovered_payload)

with np.load(recovered_buffer, allow_pickle=False) as archive:
    decrypted_arrays = {
        name: archive[name]
        for name in archive.files
    }

# Verify every tensor against the original model
assert set(decrypted_arrays) == set(model_arrays)

reconstruction_match = all(
    np.array_equal(model_arrays[name], decrypted_arrays[name])
    for name in model_arrays
)

# Load reconstructed tensors into a fresh ResNet18 instance
reconstructed_model = models.resnet18(weights=None)
reconstructed_model.fc = nn.Linear(
    reconstructed_model.fc.in_features,
    len(CLASS_NAMES)
)

reconstructed_state = {
    name: torch.from_numpy(array.copy())
    for name, array in decrypted_arrays.items()
}

reconstructed_model.load_state_dict(
    reconstructed_state,
    strict=True
)

reconstructed_model = reconstructed_model.to(DEVICE).eval()

print("=" * 65)
print("DECRYPTED MODEL RECONSTRUCTION")
print("=" * 65)

print("Recovered tensors:", len(decrypted_arrays))
print("All tensor values match:", reconstruction_match)
print("Strict state-dict loading: SUCCESS")
print("Reconstructed parameters:",
      sum(p.numel() for p in reconstructed_model.parameters()))

assert reconstruction_match

print("\nENCRYPTION-TO-MODEL-RECONSTRUCTION: SUCCESS")
