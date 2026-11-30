# Extracted from FL_Training_Final (3).ipynb, zero-based cells 91–95.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 91
# STEP 13.43: CREATE SECURE COMMUNICATION V2

import os

V2_MODULE_PATH = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "secure_communication_v2.py"
)

v2_source = r'''
import os
import json
import uuid
import time
import base64
import sqlite3
import oqs

from Crypto.Cipher import AES
from Crypto.Protocol.KDF import HKDF
from Crypto.Hash import SHA256

PROTOCOL_VERSION = "2.0"
KEM_ALGORITHM = "Kyber512"
SIGNATURE_ALGORITHM = "Falcon-512"
ENCRYPTION_ALGORITHM = "AES-256-GCM"
HKDF_CONTEXT = b"Healthcare-FL-Model-Update-v2"


def encode(data):
    return base64.b64encode(data).decode("ascii")


def decode(data):
    return base64.b64decode(data, validate=True)


def canonical_json(data):
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")


def derive_session_key(shared_secret):
    return HKDF(
        shared_secret,
        32,
        salt=None,
        hashmod=SHA256,
        context=HKDF_CONTEXT
    )


class HospitalSender:

    def __init__(
        self,
        hospital_id,
        server_public_key,
        signing_secret_key
    ):
        self.hospital_id = hospital_id
        self.server_public_key = server_public_key

        self.signer = oqs.Signature(
            SIGNATURE_ALGORITHM,
            secret_key=signing_secret_key
        )

    def create_binary_packet(self, payload, metadata):

        if not isinstance(payload, bytes):
            raise TypeError("Payload must be bytes")

        if not isinstance(metadata, dict):
            raise TypeError("Metadata must be a dictionary")

        if metadata.get("hospital_id") != self.hospital_id:
            raise ValueError("Hospital identity mismatch")

        if len(payload) > 100 * 1024 * 1024:
            raise ValueError("Payload exceeds 100 MB limit")

        message_id = uuid.uuid4().hex
        created_at = time.time()

        packet_metadata = dict(metadata)
        packet_metadata["message_id"] = message_id
        packet_metadata["created_at"] = created_at

        with oqs.KeyEncapsulation(KEM_ALGORITHM) as kem:
            kem_ciphertext, shared_secret = kem.encap_secret(
                self.server_public_key
            )

        session_key = derive_session_key(shared_secret)
        nonce = os.urandom(12)

        aad = canonical_json({
            "hospital_id": self.hospital_id,
            "metadata": packet_metadata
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
            "metadata": packet_metadata,
            "kem_ciphertext": encode(kem_ciphertext),
            "nonce": encode(nonce),
            "ciphertext": encode(ciphertext),
            "auth_tag": encode(auth_tag)
        }

        packet["signature"] = encode(
            self.signer.sign(canonical_json(packet))
        )

        return packet


class CentralServerReceiver:

    def __init__(
        self,
        hospital_public_keys,
        server_secret_key,
        replay_database
    ):
        self.kem = oqs.KeyEncapsulation(
            KEM_ALGORITHM,
            secret_key=server_secret_key
        )

        self.hospital_public_keys = hospital_public_keys
        self.replay_database = replay_database

        os.makedirs(
            os.path.dirname(os.path.abspath(replay_database)),
            exist_ok=True
        )

        with sqlite3.connect(self.replay_database) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS processed_messages (
                    hospital_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    processed_at REAL NOT NULL,
                    PRIMARY KEY (hospital_id, message_id)
                )
            """)

    def receive_binary_packet(self, packet):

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
            raise ValueError("Hospital identity mismatch")

        message_id = metadata.get("message_id")
        created_at = metadata.get("created_at")

        if not isinstance(message_id, str) or not message_id:
            raise ValueError("Missing message ID")

        if not isinstance(created_at, (int, float)):
            raise ValueError("Invalid message timestamp")

        if abs(time.time() - created_at) > 300:
            raise ValueError("Message timestamp outside allowed window")

        unsigned_packet = {
            key: value
            for key, value in packet.items()
            if key != "signature"
        }

        signature = decode(packet["signature"])

        with oqs.Signature(SIGNATURE_ALGORITHM) as verifier:
            valid = verifier.verify(
                canonical_json(unsigned_packet),
                signature,
                self.hospital_public_keys[hospital_id]
            )

        if not valid:
            raise ValueError("Invalid digital signature")

        kem_ciphertext = decode(packet["kem_ciphertext"])
        nonce = decode(packet["nonce"])
        ciphertext = decode(packet["ciphertext"])
        auth_tag = decode(packet["auth_tag"])

        if len(nonce) != 12 or len(auth_tag) != 16:
            raise ValueError("Invalid AES-GCM parameters")

        shared_secret = self.kem.decap_secret(kem_ciphertext)
        session_key = derive_session_key(shared_secret)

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

        # Persist message ID only after successful authentication.
        # The primary key prevents duplicate acceptance.
        with sqlite3.connect(self.replay_database) as connection:

            try:
                connection.execute(
                    """
                    INSERT INTO processed_messages
                    (hospital_id, message_id, processed_at)
                    VALUES (?, ?, ?)
                    """,
                    (hospital_id, message_id, time.time())
                )

            except sqlite3.IntegrityError:
                raise ValueError(
                    "Replay attack detected: duplicate message ID"
                )

        return metadata, plaintext
'''

with open(V2_MODULE_PATH, "w", encoding="utf-8") as f:
    f.write(v2_source)

print("=" * 60)
print("SECURE COMMUNICATION V2 CREATED")
print("=" * 60)
print("Module:", V2_MODULE_PATH)
print("Protocol:", "2.0")
print("Key import: Supported")
print("Signed timestamps: Supported")
print("Unique message IDs: Supported")
print("Persistent replay database: SQLite")
print("Original module modified: No")


# %% Cell 92
# STEP 13.44: TEST SECURE COMMUNICATION V2

import sys
import os
import importlib
import json

V2_MODULE_DIR = os.path.dirname(V2_MODULE_PATH)

if V2_MODULE_DIR not in sys.path:
    sys.path.insert(0, V2_MODULE_DIR)

import secure_communication_v2 as secure_v2
importlib.reload(secure_v2)

hospital_id = "hospital_0"

REPLAY_DB = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "replay_protection_test.db"
)

# Create sender using the restored hospital identity
sender = secure_v2.HospitalSender(
    hospital_id=hospital_id,
    server_public_key=server_public_key,
    signing_secret_key=hospital_private_keys[hospital_id]
)

# Create receiver using the restored central server identity
receiver = secure_v2.CentralServerReceiver(
    hospital_public_keys=hospital_public_keys,
    server_secret_key=server_secret_key,
    replay_database=REPLAY_DB
)

# Prepare a sample binary payload
original_payload = os.urandom(1024 * 1024)

metadata = {
    "hospital_id": hospital_id,
    "model_id": "brain-tumor-resnet18",
    "model_version": "global_round_10",
    "round": 11,
    "sample_count": 535,
    "payload_type": "model_state_dict"
}

# Encrypt and sign
packet = sender.create_binary_packet(
    original_payload,
    metadata
)

# Verify, decrypt and recover
recovered_metadata, recovered_payload = (
    receiver.receive_binary_packet(packet)
)

print("=" * 60)
print("SECURE COMMUNICATION V2 TEST")
print("=" * 60)

print("Hospital:", hospital_id)
print("Payload size:", len(original_payload), "bytes")
print("Recovered size:", len(recovered_payload), "bytes")
print("Message ID:", recovered_metadata["message_id"])
print("Signature verification: Passed")
print("Decryption successful:", recovered_payload == original_payload)

assert recovered_payload == original_payload

# Attempt replay
try:
    receiver.receive_binary_packet(packet)
    replay_rejected = False

except ValueError as error:
    replay_rejected = "Replay attack detected" in str(error)
    print("\nReplay attempt:", str(error))

assert replay_rejected

print("\nReplay protection:", "Passed")
print("Persistent database:", REPLAY_DB)
print("\nSECURE COMMUNICATION V2: SUCCESS")


# %% Cell 93
# STEP 13.45: INSPECT FLOWER INTEGRATION APIs

import flwr as fl
import inspect

print("=" * 60)
print("FLOWER ENVIRONMENT")
print("=" * 60)

print("Flower version:", fl.__version__)
print("ClientApp:", hasattr(fl.client, "ClientApp"))
print("ServerApp:", hasattr(fl.server, "ServerApp"))
print("NumPyClient:", hasattr(fl.client, "NumPyClient"))

print("\nNUMPY CLIENT METHODS")
print("Fit:", inspect.signature(fl.client.NumPyClient.fit))
print("Get parameters:", inspect.signature(fl.client.NumPyClient.get_parameters))

print("\nFEDAVG AGGREGATION")
print(inspect.signature(fl.server.strategy.FedAvg.aggregate_fit))

print("\nFLOWER SIMULATION")
print("Simulation available:", hasattr(fl.simulation, "run_simulation"))

print("\nFLOWER API INSPECTION COMPLETED")


# %% Cell 94
# STEP 13.46: VERIFY FLOWER ENCRYPTED PAYLOAD TRANSPORT

import numpy as np
import json
import flwr as fl

# Create a small encrypted packet
test_payload = os.urandom(1024)

test_metadata = {
    "hospital_id": "hospital_0",
    "model_id": "brain-tumor-resnet18",
    "model_version": "secure_test",
    "round": 11,
    "sample_count": 535
}

test_packet = sender.create_binary_packet(
    test_payload,
    test_metadata
)

# Serialize the packet for Flower transport
packet_bytes = json.dumps(
    test_packet,
    separators=(",", ":")
).encode("utf-8")

encrypted_array = np.frombuffer(
    packet_bytes,
    dtype=np.uint8
).copy()

# Convert to Flower Parameters
flower_parameters = fl.common.ndarrays_to_parameters(
    [encrypted_array]
)

# Recover from Flower Parameters
recovered_arrays = fl.common.parameters_to_ndarrays(
    flower_parameters
)

recovered_packet_bytes = recovered_arrays[0].tobytes()

recovered_packet = json.loads(
    recovered_packet_bytes.decode("utf-8")
)

print("=" * 60)
print("FLOWER ENCRYPTED TRANSPORT TEST")
print("=" * 60)

print("Original packet bytes:", len(packet_bytes))
print("Recovered packet bytes:", len(recovered_packet_bytes))
print("Array count:", len(recovered_arrays))
print("Array data type:", recovered_arrays[0].dtype)
print("Packet integrity:", recovered_packet == test_packet)

assert len(recovered_arrays) == 1
assert recovered_arrays[0].dtype == np.uint8
assert recovered_packet == test_packet

print("\nFLOWER TRANSPORT COMPATIBILITY: SUCCESS")


# %% Cell 95
# STEP 13.47: PREPARE FLOWER CLIENT KEY CONFIGURATIONS

# Store only serializable key material.
# OQS cryptographic objects will be created inside client processes.

flower_client_keys = {}

for client_id in range(NUM_CLIENTS):

    hospital_id = f"hospital_{client_id}"

    flower_client_keys[client_id] = {
        "hospital_id": hospital_id,
        "signing_secret_key": hospital_private_keys[hospital_id],
        "signing_public_key": hospital_public_keys[hospital_id],
        "server_public_key": server_public_key
    }

print("=" * 60)
print("FLOWER CLIENT KEY CONFIGURATION")
print("=" * 60)

print("Configured clients:", len(flower_client_keys))

for client_id, config in flower_client_keys.items():

    print(
        f"Client {client_id}: "
        f"{config['hospital_id']} | "
        f"Falcon key: {len(config['signing_secret_key'])} bytes"
    )

print("\nServer public key:", len(server_public_key), "bytes")
print("All key configurations use serializable byte values.")

assert len(flower_client_keys) == NUM_CLIENTS
assert all(
    isinstance(config["signing_secret_key"], bytes)
    and isinstance(config["server_public_key"], bytes)
    for config in flower_client_keys.values()
)

print("\nFLOWER KEY CONFIGURATION: SUCCESS")
