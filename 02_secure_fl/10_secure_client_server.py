# Extracted from FL_Training_Final (3).ipynb, zero-based cells 96–101.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 96
# STEP 13.48: IMPLEMENT ENCRYPTED FLOWER CLIENT

import io
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import flwr as fl

from collections import OrderedDict

LOCAL_EPOCHS = 30
LEARNING_RATE = 0.01
MOMENTUM = 0.9
SECURE_START_ROUND = 11


class SecureBrainTumorFlowerClient(fl.client.NumPyClient):

    def __init__(
        self,
        client_id,
        train_loader,
        key_config
    ):

        self.client_id = client_id
        self.train_loader = train_loader

        self.hospital_id = key_config["hospital_id"]

        # Initialize local ResNet18
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            len(CLASS_NAMES)
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = self.model.to(self.device)

        # Initialize hospital encryption identity
        self.sender = secure_v2.HospitalSender(
            hospital_id=self.hospital_id,
            server_public_key=key_config["server_public_key"],
            signing_secret_key=key_config["signing_secret_key"]
        )

        self.state_keys = list(self.model.state_dict().keys())

    def get_parameters(self, config):

        return [
            tensor.detach().cpu().numpy().copy()
            for tensor in self.model.state_dict().values()
        ]

    def set_parameters(self, parameters):

        if len(parameters) != len(self.state_keys):
            raise ValueError("Model parameter count mismatch")

        current_state = self.model.state_dict()

        new_state = OrderedDict()

        for key, array in zip(self.state_keys, parameters):

            new_state[key] = torch.tensor(
                array,
                dtype=current_state[key].dtype
            )

        self.model.load_state_dict(new_state, strict=True)

    def fit(self, parameters, config):

        # Load global model received from central server
        self.set_parameters(parameters)

        self.model.train()

        optimizer = optim.SGD(
            self.model.parameters(),
            lr=LEARNING_RATE,
            momentum=MOMENTUM
        )

        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_samples = 0

        # Local training
        for epoch in range(LOCAL_EPOCHS):

            for images, labels in self.train_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()

                outputs = self.model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                batch_size = labels.size(0)

                total_loss += loss.item() * batch_size
                total_samples += batch_size

        average_loss = total_loss / max(total_samples, 1)

        # Serialize complete locally trained model state
        model_arrays = {
            key: tensor.detach().cpu().numpy()
            for key, tensor in self.model.state_dict().items()
        }

        buffer = io.BytesIO()

        np.savez_compressed(
            buffer,
            **model_arrays
        )

        model_payload = buffer.getvalue()

        # Flower server rounds 1, 2, 3 correspond to
        # experiment rounds 11, 12, 13, etc.
        experiment_round = int(
            config.get("experiment_round", SECURE_START_ROUND)
        )

        metadata = {
            "hospital_id": self.hospital_id,
            "model_id": "brain-tumor-resnet18",
            "model_version": f"secure_round_{experiment_round}",
            "round": experiment_round,
            "sample_count": len(self.train_loader.dataset),
            "tensor_count": len(model_arrays),
            "payload_type": "model_state_dict"
        }

        # Encrypt and digitally sign the complete model payload
        encrypted_packet = self.sender.create_binary_packet(
            model_payload,
            metadata
        )

        # Convert encrypted packet to Flower-compatible uint8 array
        packet_bytes = json.dumps(
            encrypted_packet,
            separators=(",", ":")
        ).encode("utf-8")

        encrypted_parameters = [
            np.frombuffer(
                packet_bytes,
                dtype=np.uint8
            ).copy()
        ]

        return (
            encrypted_parameters,
            len(self.train_loader.dataset),
            {
                "train_loss": float(average_loss),
                "encrypted": True,
                "experiment_round": experiment_round
            }
        )

    def evaluate(self, parameters, config):

        # Evaluation is performed centrally by the server.
        return 0.0, len(self.train_loader.dataset), {}


print("=" * 60)
print("ENCRYPTED FLOWER CLIENT IMPLEMENTED")
print("=" * 60)

print("Client class:", SecureBrainTumorFlowerClient.__name__)
print("Architecture: ResNet18")
print("Local epochs:", LOCAL_EPOCHS)
print("Optimizer: SGD")
print("Learning rate:", LEARNING_RATE)
print("Momentum:", MOMENTUM)
print("Return format: Single encrypted uint8 array")
print("Original client class modified: No")

print("\nCLIENT IMPLEMENTATION: READY")


# %% Cell 97
# STEP 13.49: IMPLEMENT SECURE SERVER-SIDE FEDAVG

import os
import io
import json
import numpy as np
import flwr as fl

from flwr.compat.common.typing import FitRes


# Persistent replay database for the actual Flower experiment
FLOWER_REPLAY_DB = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "flower_replay_protection.db"
)

# Initialize the server using provisioned keys
secure_flower_receiver = secure_v2.CentralServerReceiver(
    hospital_public_keys=hospital_public_keys,
    server_secret_key=server_secret_key,
    replay_database=FLOWER_REPLAY_DB
)


# Flower server round 1 maps to experiment round 11
def secure_fit_config(server_round):

    return {
        "experiment_round": server_round + 10
    }


class SecureFedAvg(fl.server.strategy.FedAvg):

    def __init__(self, secure_receiver, **kwargs):

        super().__init__(**kwargs)

        self.secure_receiver = secure_receiver

        self.model_state_keys = list(model.state_dict().keys())

        self.model_state_shapes = {
            key: tuple(value.shape)
            for key, value in model.state_dict().items()
        }

    def aggregate_fit(self, server_round, results, failures):

        if not results:
            return None, {}

        expected_round = server_round + 10

        decrypted_results = []

        print(
            f"\nSECURE AGGREGATION - EXPERIMENT ROUND "
            f"{expected_round}"
        )

        for client_proxy, fit_res in results:

            if fit_res.status.code != fl.common.Code.OK:
                raise ValueError("Unsuccessful client response")

            # Flower must receive exactly one encrypted uint8 array
            encrypted_arrays = fl.common.parameters_to_ndarrays(
                fit_res.parameters
            )

            if len(encrypted_arrays) != 1:
                raise ValueError("Invalid encrypted packet structure")

            if encrypted_arrays[0].dtype != np.uint8:
                raise ValueError("Encrypted packet must be uint8")

            packet = json.loads(
                encrypted_arrays[0].tobytes().decode("utf-8")
            )

            # Verify signature, timestamp, replay status and decrypt
            metadata, plaintext = (
                self.secure_receiver.receive_binary_packet(packet)
            )

            hospital_id = metadata["hospital_id"]

            if hospital_id not in hospital_public_keys:
                raise ValueError("Unregistered hospital")

            if metadata.get("round") != expected_round:
                raise ValueError("Experiment round mismatch")

            if metadata.get("model_version") != (
                f"secure_round_{expected_round}"
            ):
                raise ValueError("Model version mismatch")

            if metadata.get("sample_count") != fit_res.num_examples:
                raise ValueError("Sample count mismatch")

            if metadata.get("tensor_count") != len(
                self.model_state_keys
            ):
                raise ValueError("Tensor count mismatch")

            # Reconstruct the original model state arrays
            with np.load(
                io.BytesIO(plaintext),
                allow_pickle=False
            ) as archive:

                if list(archive.files) != self.model_state_keys:
                    raise ValueError("Model state key mismatch")

                recovered_arrays = []

                for key in self.model_state_keys:

                    array = archive[key]

                    if tuple(array.shape) != (
                        self.model_state_shapes[key]
                    ):
                        raise ValueError(
                            f"Tensor shape mismatch: {key}"
                        )

                    recovered_arrays.append(array)

            restored_parameters = (
                fl.common.ndarrays_to_parameters(
                    recovered_arrays
                )
            )

            # Reconstruct FitRes with authenticated model parameters
            restored_fit_res = FitRes(
                status=fit_res.status,
                parameters=restored_parameters,
                num_examples=fit_res.num_examples,
                metrics=fit_res.metrics
            )

            decrypted_results.append(
                (client_proxy, restored_fit_res)
            )

            print(
                f"Authenticated {hospital_id}: "
                f"{fit_res.num_examples} samples"
            )

        if len(decrypted_results) != NUM_CLIENTS:
            raise ValueError(
                "Expected all 10 authenticated clients"
            )

        print(
            "Authenticated clients:",
            len(decrypted_results)
        )

        # Only decrypted, verified updates reach FedAvg
        return super().aggregate_fit(
            server_round,
            decrypted_results,
            failures
        )


print("=" * 60)
print("SECURE FEDAVG STRATEGY CREATED")
print("=" * 60)

print("Server identity: Restored Kyber512")
print("Trusted hospital keys:", len(hospital_public_keys))
print("Signature verification: Enabled")
print("AES-GCM authentication: Enabled")
print("Replay protection: Persistent SQLite")
print("Round validation: Enabled")
print("Tensor validation: Enabled")
print("Aggregation: FedAvg")

print("\nSECURE SERVER STRATEGY: READY")


# %% Cell 98
# STEP 13.50: FULL RESNET18 MODEL ENCRYPTION TEST

import io
import os
import time
import json
import numpy as np

# Serialize the restored Round 10 model
model_arrays = {
    name: tensor.detach().cpu().numpy()
    for name, tensor in model.state_dict().items()
}

buffer = io.BytesIO()

np.savez_compressed(
    buffer,
    **model_arrays
)

model_payload = buffer.getvalue()

# Use an independent test receiver
MODEL_TEST_DB = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "resnet18_encryption_test.db"
)

model_test_sender = secure_v2.HospitalSender(
    hospital_id="hospital_0",
    server_public_key=server_public_key,
    signing_secret_key=hospital_private_keys["hospital_0"]
)

model_test_receiver = secure_v2.CentralServerReceiver(
    hospital_public_keys=hospital_public_keys,
    server_secret_key=server_secret_key,
    replay_database=MODEL_TEST_DB
)

metadata = {
    "hospital_id": "hospital_0",
    "model_id": "brain-tumor-resnet18",
    "model_version": "secure_round_11",
    "round": 11,
    "sample_count": 535,
    "tensor_count": len(model_arrays),
    "payload_type": "model_state_dict"
}

# Encrypt
start = time.time()

encrypted_packet = model_test_sender.create_binary_packet(
    model_payload,
    metadata
)

encryption_time = time.time() - start

# Decrypt
start = time.time()

recovered_metadata, recovered_payload = (
    model_test_receiver.receive_binary_packet(
        encrypted_packet
    )
)

decryption_time = time.time() - start

# Verify all tensors
with np.load(
    io.BytesIO(recovered_payload),
    allow_pickle=False
) as recovered_archive:

    assert list(recovered_archive.files) == list(model_arrays.keys())

    tensor_matches = all(
        np.array_equal(
            model_arrays[name],
            recovered_archive[name]
        )
        for name in model_arrays
    )

print("=" * 60)
print("FULL RESNET18 ENCRYPTION TEST")
print("=" * 60)

print("Model tensors:", len(model_arrays))
print("Original payload:", round(len(model_payload) / (1024**2), 2), "MB")
print("Encrypted ciphertext:", round(len(
    __import__("base64").b64decode(encrypted_packet["ciphertext"])
) / (1024**2), 2), "MB")

print("Encryption time:", round(encryption_time, 2), "seconds")
print("Decryption time:", round(decryption_time, 2), "seconds")

print("Recovered tensors:", len(model_arrays))
print("All tensors match:", tensor_matches)
print("Metadata round:", recovered_metadata["round"])

assert tensor_matches
assert recovered_payload == model_payload

print("\nFULL MODEL ENCRYPTION: SUCCESS")


# %% Cell 99
# STEP 13.51: SECURE FEDAVG END-TO-END SMOKE TEST

import io
import json
import numpy as np
import flwr as fl

from flwr.compat.common.typing import FitRes

# Use one client for this smoke test
# Restore NUM_CLIENTS after the test
original_num_clients = NUM_CLIENTS
NUM_CLIENTS = 1

try:

    hospital_id = "hospital_0"
    sample_count = len(client_loaders[0].dataset)

    # Serialize the actual Round 10 model state
    arrays = {
        key: value.detach().cpu().numpy()
        for key, value in model.state_dict().items()
    }

    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    payload = buffer.getvalue()

    # Create authenticated encrypted client update
    test_sender = secure_v2.HospitalSender(
        hospital_id,
        server_public_key,
        hospital_private_keys[hospital_id]
    )

    packet = test_sender.create_binary_packet(
        payload,
        {
            "hospital_id": hospital_id,
            "model_id": "brain-tumor-resnet18",
            "model_version": "secure_round_11",
            "round": 11,
            "sample_count": sample_count,
            "tensor_count": len(arrays),
            "payload_type": "model_state_dict"
        }
    )

    packet_bytes = json.dumps(
        packet,
        separators=(",", ":")
    ).encode("utf-8")

    encrypted_parameters = fl.common.ndarrays_to_parameters([
        np.frombuffer(packet_bytes, dtype=np.uint8).copy()
    ])

    # Construct Flower FitRes
    fit_res = FitRes(
        status=fl.common.Status(
            code=fl.common.Code.OK,
            message="Success"
        ),
        parameters=encrypted_parameters,
        num_examples=sample_count,
        metrics={"train_loss": 0.25}
    )

    # Configure a one-client secure FedAvg strategy
    test_strategy = SecureFedAvg(
        secure_receiver=secure_flower_receiver,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=1,
        min_evaluate_clients=0,
        min_available_clients=1,
        accept_failures=False,
        on_fit_config_fn=secure_fit_config
    )

    # Execute server-side verification, decryption and FedAvg
    aggregated_parameters, aggregated_metrics = (
        test_strategy.aggregate_fit(
            server_round=1,
            results=[(None, fit_res)],
            failures=[]
        )
    )

    assert aggregated_parameters is not None

    # Recover aggregated model parameters
    aggregated_arrays = fl.common.parameters_to_ndarrays(
        aggregated_parameters
    )

    # Compare against original model state
    integrity = all(
        np.array_equal(original, recovered)
        for original, recovered in zip(
            arrays.values(),
            aggregated_arrays
        )
    )

    print("\n" + "=" * 60)
    print("SECURE FEDAVG SMOKE TEST RESULTS")
    print("=" * 60)

    print("Authenticated hospital:", hospital_id)
    print("Experiment round:", 11)
    print("Aggregated tensors:", len(aggregated_arrays))
    print("Sample count:", sample_count)
    print("Model integrity:", integrity)
    print("FedAvg aggregation:", "Successful")

    assert integrity

    print("\nSECURE FEDAVG SMOKE TEST: SUCCESS")

finally:
    NUM_CLIENTS = original_num_clients


# %% Cell 100
# STEP 13.52: STRENGTHEN SECURE FEDAVG VALIDATION

def aggregate_secure_fit_metrics(metrics):

    total_samples = sum(
        num_examples for num_examples, _ in metrics
    )

    if total_samples == 0:
        return {}

    weighted_loss = sum(
        num_examples * values["train_loss"]
        for num_examples, values in metrics
    ) / total_samples

    return {
        "weighted_train_loss": float(weighted_loss)
    }


class SecureFedAvg(fl.server.strategy.FedAvg):

    def __init__(self, secure_receiver, **kwargs):

        super().__init__(**kwargs)

        self.secure_receiver = secure_receiver
        self.model_state_keys = list(model.state_dict().keys())

        self.model_state_shapes = {
            key: tuple(value.shape)
            for key, value in model.state_dict().items()
        }

    def aggregate_fit(self, server_round, results, failures):

        if not results:
            return None, {}

        if failures and not self.accept_failures:
            raise RuntimeError("Client failures detected; aborting round.")

        expected_round = server_round + 10
        expected_hospitals = {
            f"hospital_{i}" for i in range(NUM_CLIENTS)
        }

        seen_hospitals = set()
        decrypted_results = []

        print(
            f"\nSECURE AGGREGATION - EXPERIMENT ROUND {expected_round}"
        )

        for client_proxy, fit_res in results:

            if fit_res.status.code != fl.common.Code.OK:
                raise ValueError("Unsuccessful client response")

            encrypted_arrays = fl.common.parameters_to_ndarrays(
                fit_res.parameters
            )

            if len(encrypted_arrays) != 1:
                raise ValueError("Invalid encrypted packet structure")

            if encrypted_arrays[0].dtype != np.uint8:
                raise ValueError("Encrypted packet must be uint8")

            packet = json.loads(
                encrypted_arrays[0].tobytes().decode("utf-8")
            )

            metadata, plaintext = (
                self.secure_receiver.receive_binary_packet(packet)
            )

            hospital_id = metadata["hospital_id"]

            if hospital_id not in expected_hospitals:
                raise ValueError("Unexpected hospital identity")

            if hospital_id in seen_hospitals:
                raise ValueError("Duplicate hospital update detected")

            seen_hospitals.add(hospital_id)

            if metadata.get("round") != expected_round:
                raise ValueError("Experiment round mismatch")

            if metadata.get("model_version") != (
                f"secure_round_{expected_round}"
            ):
                raise ValueError("Model version mismatch")

            if metadata.get("sample_count") != fit_res.num_examples:
                raise ValueError("Sample count mismatch")

            if metadata.get("tensor_count") != len(
                self.model_state_keys
            ):
                raise ValueError("Tensor count mismatch")

            with np.load(
                io.BytesIO(plaintext),
                allow_pickle=False
            ) as archive:

                if list(archive.files) != self.model_state_keys:
                    raise ValueError("Model state key mismatch")

                recovered_arrays = []

                for key in self.model_state_keys:

                    array = archive[key]

                    if tuple(array.shape) != self.model_state_shapes[key]:
                        raise ValueError(f"Tensor shape mismatch: {key}")

                    if array.dtype != model.state_dict()[key].cpu().numpy().dtype:
                        raise ValueError(f"Tensor dtype mismatch: {key}")

                    recovered_arrays.append(array)

            restored_parameters = fl.common.ndarrays_to_parameters(
                recovered_arrays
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

            print(f"Authenticated: {hospital_id}")

        if seen_hospitals != expected_hospitals:
            missing = expected_hospitals - seen_hospitals
            raise ValueError(f"Missing hospital updates: {sorted(missing)}")

        print("All 10 unique hospital identities verified.")

        return super().aggregate_fit(
            server_round,
            decrypted_results,
            failures
        )


print("SecureFedAvg updated.")
print("Unique hospital validation: Enabled")
print("Missing client validation: Enabled")
print("Tensor shape and dtype validation: Enabled")
print("Weighted training-loss aggregation: Enabled")


# %% Cell 101
# STEP 13.53: TEN-CLIENT SECURE FEDAVG TEST

import os
import io
import json
import numpy as np
import flwr as fl

from flwr.compat.common.typing import FitRes

# Independent replay database for this test
TEN_CLIENT_TEST_DB = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "ten_client_test.db"
)

test_receiver = secure_v2.CentralServerReceiver(
    hospital_public_keys=hospital_public_keys,
    server_secret_key=server_secret_key,
    replay_database=TEN_CLIENT_TEST_DB
)

# Serialize the actual Round 10 global model once
test_arrays = {
    key: tensor.detach().cpu().numpy()
    for key, tensor in model.state_dict().items()
}

buffer = io.BytesIO()
np.savez_compressed(buffer, **test_arrays)
test_payload = buffer.getvalue()

# Generate one independently encrypted update per hospital
test_results = []

print("Preparing 10 authenticated hospital updates...\n")

for client_id in range(NUM_CLIENTS):

    hospital_id = f"hospital_{client_id}"
    sample_count = len(client_loaders[client_id].dataset)

    sender_instance = secure_v2.HospitalSender(
        hospital_id=hospital_id,
        server_public_key=server_public_key,
        signing_secret_key=hospital_private_keys[hospital_id]
    )

    metadata = {
        "hospital_id": hospital_id,
        "model_id": "brain-tumor-resnet18",
        "model_version": "secure_round_11",
        "round": 11,
        "sample_count": sample_count,
        "tensor_count": len(test_arrays),
        "payload_type": "model_state_dict"
    }

    packet = sender_instance.create_binary_packet(
        test_payload,
        metadata
    )

    packet_bytes = json.dumps(
        packet,
        separators=(",", ":")
    ).encode("utf-8")

    encrypted_parameters = fl.common.ndarrays_to_parameters([
        np.frombuffer(
            packet_bytes,
            dtype=np.uint8
        ).copy()
    ])

    fit_res = FitRes(
        status=fl.common.Status(
            code=fl.common.Code.OK,
            message="Success"
        ),
        parameters=encrypted_parameters,
        num_examples=sample_count,
        metrics={"train_loss": 0.25 + client_id * 0.01}
    )

    test_results.append((None, fit_res))

    print(
        f"{hospital_id}: "
        f"{sample_count} samples | "
        f"Encrypted packet: {len(packet_bytes) / (1024**2):.2f} MB"
    )

# Create the secure FedAvg strategy
ten_client_strategy = SecureFedAvg(
    secure_receiver=test_receiver,
    fraction_fit=1.0,
    fraction_evaluate=0.0,
    min_fit_clients=NUM_CLIENTS,
    min_evaluate_clients=0,
    min_available_clients=NUM_CLIENTS,
    accept_failures=False,
    on_fit_config_fn=secure_fit_config,
    fit_metrics_aggregation_fn=aggregate_secure_fit_metrics
)

# Execute all 10 encrypted updates through secure aggregation
aggregated_parameters, aggregated_metrics = (
    ten_client_strategy.aggregate_fit(
        server_round=1,
        results=test_results,
        failures=[]
    )
)

assert aggregated_parameters is not None

aggregated_arrays = fl.common.parameters_to_ndarrays(
    aggregated_parameters
)

# Since all clients submitted identical weights,
# weighted FedAvg must reproduce the original model.
model_integrity = all(
    np.allclose(original, aggregated, rtol=1e-5, atol=1e-6)
    for original, aggregated in zip(
        test_arrays.values(),
        aggregated_arrays
    )
)

print("\n" + "=" * 65)
print("TEN-CLIENT SECURE FEDAVG TEST RESULTS")
print("=" * 65)

print("Authenticated hospitals:", len(test_results))
print("Expected hospitals:", NUM_CLIENTS)
print("Aggregated tensors:", len(aggregated_arrays))
print("Total training samples:", sum(
    fit_res.num_examples for _, fit_res in test_results
))
print("Weighted training loss:", aggregated_metrics)
print("Model integrity:", model_integrity)

assert len(aggregated_arrays) == 122
assert model_integrity

print("\nTEN-CLIENT SECURE FEDAVG: SUCCESS")
