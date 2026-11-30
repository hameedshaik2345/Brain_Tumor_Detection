# Extracted from FL_Training_Final (3).ipynb, zero-based cells 63–72.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 63
# STEP 13.15: INSPECT FLOWER MESSAGE API

import flwr as fl
import inspect

print("=" * 65)
print("FLOWER MESSAGE API INSPECTION")
print("=" * 65)

print("\nFlower version:", fl.__version__)

print("\nClientApp methods:")
print([name for name in dir(fl.client.ClientApp)
       if not name.startswith("_")])

print("\nServerApp methods:")
print([name for name in dir(fl.server.ServerApp)
       if not name.startswith("_")])

print("\nMessage class:")
print(inspect.signature(fl.common.Message))

print("\nRecordDict class:")
print(inspect.signature(fl.common.RecordDict))

print("\nArrayRecord available:",
      hasattr(fl.common, "ArrayRecord"))

print("MetricRecord available:",
      hasattr(fl.common, "MetricRecord"))

print("\nFlower API inspection completed.")


# %% Cell 64
# STEP 13.16: INSPECT FLOWER RECORD STRUCTURES

import flwr as fl
import inspect

print("=" * 65)
print("FLOWER RECORD STRUCTURE INSPECTION")
print("=" * 65)

print("\nArrayRecord:")
print("Constructor:", inspect.signature(fl.common.ArrayRecord))
print("Methods:", [
    name for name in dir(fl.common.ArrayRecord)
    if not name.startswith("_")
])

print("\nMetricRecord:")
print("Constructor:", inspect.signature(fl.common.MetricRecord))
print("Methods:", [
    name for name in dir(fl.common.MetricRecord)
    if not name.startswith("_")
])

print("\nRecordDict:")
print("Methods:", [
    name for name in dir(fl.common.RecordDict)
    if not name.startswith("_")
])

print("\nMessage metadata:")
print("Metadata class:", fl.common.Metadata)
print("Constructor:", inspect.signature(fl.common.Metadata))

print("\nInspection completed.")


# %% Cell 65
# STEP 13.17: INSPECT FLOWER APP HANDLERS

import inspect
import flwr as fl

print("=" * 65)
print("FLOWER CLIENT/SERVER HANDLER INSPECTION")
print("=" * 65)

print("\n--- ClientApp.train ---")
print(inspect.getsource(fl.client.ClientApp.train))

print("\n--- ClientApp.query ---")
print(inspect.getsource(fl.client.ClientApp.query))

print("\n--- ServerApp.main ---")
print(inspect.getsource(fl.server.ServerApp.main))

print("\nInspection completed.")


# %% Cell 66
# STEP 13.18: INSPECT FEDAVG AGGREGATION INTERFACE

import inspect
import flwr as fl

print("=" * 65)
print("FEDAVG AGGREGATION INTERFACE")
print("=" * 65)

print("\naggregate_fit signature:")
print(inspect.signature(fl.server.strategy.FedAvg.aggregate_fit))

print("\naggregate_fit implementation:")
print(inspect.getsource(fl.server.strategy.FedAvg.aggregate_fit))

print("\nParameters class:")
print(inspect.signature(fl.common.Parameters))

print("\nndarrays_to_parameters:")
print(inspect.signature(fl.common.ndarrays_to_parameters))

print("\nparameters_to_ndarrays:")
print(inspect.signature(fl.common.parameters_to_ndarrays))

print("\nInspection completed.")


# %% Cell 67
# STEP 13.19: INSPECT FLOWER FIT RESPONSE

import inspect
import flwr as fl

# Correct location for FitRes in modern Flower versions
FitRes = fl.common.FitRes

print("=" * 65)
print("FLOWER FIT RESPONSE STRUCTURE")
print("=" * 65)

print("\nFitRes constructor:")
print(inspect.signature(FitRes))

print("\nFitRes fields:")
print(FitRes.__annotations__)

print("\nParameters fields:")
print(fl.common.Parameters.__annotations__)

print("\nNumPy conversion functions:")
print("ndarrays_to_parameters:",
      fl.common.ndarrays_to_parameters)

print("parameters_to_ndarrays:",
      fl.common.parameters_to_ndarrays)

print("\nInspection completed.")


# %% Cell 68
# STEP 13.20: TEST ENCRYPTED PACKET WITH FLOWER PARAMETERS

import json
import numpy as np
import flwr as fl

# Serialize encrypted packet into bytes
packet_bytes = secure_communication.canonical_json(
    encrypted_packet
)

# Convert bytes into a NumPy uint8 array
encrypted_array = np.frombuffer(
    packet_bytes,
    dtype=np.uint8
).copy()

# Package using Flower's standard Parameters format
flower_parameters = fl.common.ndarrays_to_parameters(
    [encrypted_array]
)

# Recover the encrypted packet from Flower Parameters
recovered_arrays = fl.common.parameters_to_ndarrays(
    flower_parameters
)

recovered_packet_bytes = recovered_arrays[0].tobytes()

recovered_packet = json.loads(
    recovered_packet_bytes.decode("utf-8")
)

print("=" * 65)
print("FLOWER ENCRYPTED PACKET COMPATIBILITY")
print("=" * 65)

print("Original packet size:", len(packet_bytes), "bytes")
print("Flower tensor count:", len(recovered_arrays))
print("Flower tensor dtype:", recovered_arrays[0].dtype)
print("Recovered packet matches:",
      recovered_packet == encrypted_packet)

assert len(recovered_arrays) == 1
assert recovered_arrays[0].dtype == np.uint8
assert recovered_packet == encrypted_packet

print("\nFLOWER PACKET COMPATIBILITY: PASSED")


# %% Cell 69
# STEP 13.21: INSPECT FLOWER RESPONSE STATUS

import flwr as fl
import inspect

print("=" * 65)
print("FLOWER RESPONSE STATUS INSPECTION")
print("=" * 65)

print("\nStatus constructor:")
print(inspect.signature(fl.common.Status))

print("\nStatus codes:")
print(list(fl.common.Code))

print("\nFitRes constructor:")
print(inspect.signature(fl.compat.common.FitRes))

print("\nFedAvg strategy available:",
      hasattr(fl.server.strategy, "FedAvg"))

print("\nInspection completed.")


# %% Cell 70
# STEP 13.22A: FIX FITRES IMPORT AND RERUN SECURE FEDAVG

import io
import json
import numpy as np
import flwr as fl

from flwr.compat.common.typing import FitRes
from secure_communication import (
    HospitalSender,
    CentralServerReceiver
)

# 1. Initialize trusted hospital identities
secure_server = CentralServerReceiver(
    hospital_public_keys={}
)

hospital_senders = {}

for hospital_id in ["hospital_A", "hospital_B"]:
    sender = HospitalSender(
        hospital_id,
        secure_server.public_key
    )
    hospital_senders[hospital_id] = sender
    secure_server.hospital_public_keys[hospital_id] = (
        sender.signing_public_key
    )


# 2. Define SecureFedAvg
class SecureFedAvg(fl.server.strategy.FedAvg):

    def __init__(self, secure_receiver, **kwargs):
        super().__init__(**kwargs)
        self.secure_receiver = secure_receiver

    def aggregate_fit(self, server_round, results, failures):

        if not results:
            return None, {}

        decrypted_results = []

        for client_proxy, fit_res in results:

            if fit_res.status.code != fl.common.Code.OK:
                raise ValueError("Unsuccessful client response")

            encrypted_arrays = (
                fl.common.parameters_to_ndarrays(
                    fit_res.parameters
                )
            )

            if len(encrypted_arrays) != 1:
                raise ValueError("Unexpected encrypted packet structure")

            packet = json.loads(
                encrypted_arrays[0].tobytes().decode("utf-8")
            )

            metadata, plaintext = (
                self.secure_receiver.receive_binary_packet(packet)
            )

            if metadata.get("round") != server_round:
                raise ValueError("Unexpected training round")

            with np.load(
                io.BytesIO(plaintext),
                allow_pickle=False
            ) as archive:
                recovered_arrays = [
                    archive[name] for name in archive.files
                ]

            restored_parameters = (
                fl.common.ndarrays_to_parameters(recovered_arrays)
            )

            restored_fit_res = FitRes(
                status=fit_res.status,
                parameters=restored_parameters,
                num_examples=fit_res.num_examples,
                metrics=fit_res.metrics
            )

            decrypted_results.append(
                (client_proxy, restored_fit_res)
            )

        return super().aggregate_fit(
            server_round,
            decrypted_results,
            failures
        )


# 3. Create two synthetic hospital updates
synthetic_updates = {
    "hospital_A": {
        "layer.weight": np.array([1.0, 3.0], dtype=np.float32)
    },
    "hospital_B": {
        "layer.weight": np.array([5.0, 7.0], dtype=np.float32)
    }
}

sample_counts = {
    "hospital_A": 2,
    "hospital_B": 1
}

encrypted_fit_results = []

for hospital_id, arrays in synthetic_updates.items():

    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)

    metadata = {
        "hospital_id": hospital_id,
        "model_id": "secure-fedavg-test",
        "model_version": "test_round_1",
        "round": 1,
        "tensor_count": len(arrays)
    }

    packet = hospital_senders[hospital_id].create_binary_packet(
        buffer.getvalue(),
        metadata
    )

    packet_bytes = secure_communication.canonical_json(packet)

    flower_parameters = fl.common.ndarrays_to_parameters([
        np.frombuffer(packet_bytes, dtype=np.uint8).copy()
    ])

    fit_res = FitRes(
        status=fl.common.Status(
            code=fl.common.Code.OK,
            message="Encrypted update received"
        ),
        parameters=flower_parameters,
        num_examples=sample_counts[hospital_id],
        metrics={"train_loss": 0.5}
    )

    encrypted_fit_results.append((None, fit_res))


# 4. Execute secure weighted aggregation
secure_strategy = SecureFedAvg(
    secure_receiver=secure_server,
    fraction_fit=1.0,
    fraction_evaluate=0.0,
    min_fit_clients=2,
    min_evaluate_clients=0,
    min_available_clients=2,
    accept_failures=False,
    inplace=False
)

aggregated_parameters, aggregated_metrics = (
    secure_strategy.aggregate_fit(
        server_round=1,
        results=encrypted_fit_results,
        failures=[]
    )
)

aggregated_arrays = fl.common.parameters_to_ndarrays(
    aggregated_parameters
)

expected = np.array(
    [7.0 / 3.0, 13.0 / 3.0],
    dtype=np.float32
)

print("=" * 65)
print("SECURE FEDAVG PROTOTYPE RESULTS")
print("=" * 65)

print("Hospitals processed:", len(encrypted_fit_results))
print("Encrypted responses verified and decrypted: True")
print("Sample counts:", sample_counts)
print("Aggregated weights:", aggregated_arrays[0])
print("Expected weighted average:", expected)

assert np.allclose(aggregated_arrays[0], expected)

print("\nSECURE FEDAVG AGGREGATION: SUCCESS")


# %% Cell 71
# STEP 13.23: ENCRYPTED PACKET TAMPER-DETECTION TEST

import copy

# Create a fresh encrypted packet
test_metadata = {
    "hospital_id": "hospital_A",
    "model_id": "secure-fedavg-test",
    "model_version": "test_round_2",
    "round": 2,
    "tensor_count": 1
}

test_payload = b"Confidential healthcare model update"

valid_packet = hospital_senders["hospital_A"].create_binary_packet(
    test_payload,
    test_metadata
)

# Create a modified copy of the packet
tampered_packet = copy.deepcopy(valid_packet)

ciphertext_bytes = bytearray(
    __import__("base64").b64decode(
        tampered_packet["ciphertext"]
    )
)

ciphertext_bytes[0] ^= 1

tampered_packet["ciphertext"] = (
    __import__("base64").b64encode(
        bytes(ciphertext_bytes)
    ).decode("ascii")
)

# Test valid packet
valid_packet_accepted = False

try:
    metadata, recovered = secure_server.receive_binary_packet(
        valid_packet
    )
    valid_packet_accepted = recovered == test_payload
except Exception:
    pass

# Test modified packet
tampered_packet_rejected = False

try:
    secure_server.receive_binary_packet(tampered_packet)
except Exception as error:
    tampered_packet_rejected = True
    rejection_reason = str(error)

print("=" * 65)
print("SECURE PACKET TAMPER-DETECTION RESULTS")
print("=" * 65)

print("Valid packet accepted:", valid_packet_accepted)
print("Modified packet rejected:", tampered_packet_rejected)

if tampered_packet_rejected:
    print("Rejection reason:", rejection_reason)

assert valid_packet_accepted
assert tampered_packet_rejected

print("\nTAMPER-DETECTION TEST: PASSED")


# %% Cell 72
# STEP 13.24: ADD REPLAY PROTECTION

import time
import uuid
import secure_communication

# Preserve existing tested methods
_original_create_binary_packet = (
    secure_communication.HospitalSender.create_binary_packet
)

_original_receive_binary_packet = (
    secure_communication.CentralServerReceiver.receive_binary_packet
)


# Add a unique ID and timestamp, then sign the complete packet
def create_binary_packet_with_replay_protection(
    self, payload, metadata
):

    packet = _original_create_binary_packet(
        self, payload, metadata
    )

    packet["message_id"] = uuid.uuid4().hex
    packet["created_at"] = time.time()

    # Re-sign after adding replay-protection fields
    packet.pop("signature")

    signature = self.signer.sign(
        secure_communication.canonical_json(packet)
    )

    packet["signature"] = __import__("base64").b64encode(
        signature
    ).decode("ascii")

    return packet


# Verify timestamp and prevent previously accepted messages
def receive_binary_packet_with_replay_protection(
    self, packet
):

    message_id = packet.get("message_id")
    created_at = packet.get("created_at")

    if not isinstance(message_id, str) or not message_id:
        raise ValueError("Missing or invalid message ID")

    if not isinstance(created_at, (int, float)):
        raise ValueError("Missing or invalid timestamp")

    if abs(time.time() - created_at) > 300:
        raise ValueError("Packet timestamp outside allowed window")

    if not hasattr(self, "_processed_message_ids"):
        self._processed_message_ids = set()

    if message_id in self._processed_message_ids:
        raise ValueError("Replay attack detected: duplicate message ID")

    # Original method verifies Falcon signature and AES-GCM tag
    result = _original_receive_binary_packet(self, packet)

    # Record only after successful authentication and decryption
    self._processed_message_ids.add(message_id)

    return result


# Register the extended methods
secure_communication.HospitalSender.create_binary_packet = (
    create_binary_packet_with_replay_protection
)

secure_communication.CentralServerReceiver.receive_binary_packet = (
    receive_binary_packet_with_replay_protection
)


# Test with a fresh message
replay_metadata = {
    "hospital_id": "hospital_A",
    "model_id": "secure-fedavg-test",
    "model_version": "replay_test",
    "round": 3,
    "tensor_count": 1
}

replay_payload = b"Confidential model update for round 3"

replay_packet = hospital_senders["hospital_A"].create_binary_packet(
    replay_payload,
    replay_metadata
)

# First delivery must succeed
first_delivery_success = False

try:
    _, recovered = secure_server.receive_binary_packet(replay_packet)
    first_delivery_success = recovered == replay_payload
except Exception as error:
    print("First delivery error:", error)


# Second delivery must be rejected
replay_rejected = False

try:
    secure_server.receive_binary_packet(replay_packet)
except ValueError as error:
    replay_rejected = "Replay attack detected" in str(error)
    print("Replay rejection:", error)


print("\n" + "=" * 65)
print("REPLAY PROTECTION RESULTS")
print("=" * 65)

print("Message ID:", replay_packet["message_id"])
print("Timestamp included:", "created_at" in replay_packet)
print("First delivery accepted:", first_delivery_success)
print("Second delivery rejected:", replay_rejected)

assert first_delivery_success
assert replay_rejected

print("\nREPLAY PROTECTION TEST: PASSED")
