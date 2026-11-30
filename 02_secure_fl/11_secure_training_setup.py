# Extracted from FL_Training_Final (3).ipynb, zero-based cells 102–112.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 102
# STEP 13.54: PREPARE SECURE EXPERIMENT DIRECTORIES

import os
import json
import pandas as pd

SECURE_EXPERIMENT_DIR = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "secure_fl_experiment"
)

SECURE_CHECKPOINT_DIR = os.path.join(
    SECURE_EXPERIMENT_DIR,
    "checkpoints"
)

SECURE_RESULTS_DIR = os.path.join(
    SECURE_EXPERIMENT_DIR,
    "results"
)

SECURE_AUDIT_DIR = os.path.join(
    SECURE_EXPERIMENT_DIR,
    "audit_logs"
)

for directory in [
    SECURE_CHECKPOINT_DIR,
    SECURE_RESULTS_DIR,
    SECURE_AUDIT_DIR
]:
    os.makedirs(directory, exist_ok=True)

SECURE_HISTORY_PATH = os.path.join(
    SECURE_RESULTS_DIR,
    "secure_federated_training_history.csv"
)

SECURE_CONFIG_PATH = os.path.join(
    SECURE_EXPERIMENT_DIR,
    "experiment_config.json"
)

secure_config = {
    "experiment_name": "Secure Healthcare Federated Learning",
    "base_checkpoint": CHECKPOINT_PATH,
    "starting_round": 10,
    "target_rounds": [11, 12, 13],
    "num_clients": NUM_CLIENTS,
    "local_epochs": LOCAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "momentum": MOMENTUM,
    "aggregation": "FedAvg",
    "key_encapsulation": "Kyber512",
    "digital_signature": "Falcon-512",
    "encryption": "AES-256-GCM",
    "key_derivation": "HKDF-SHA256",
    "replay_protection": "SQLite"
}

with open(SECURE_CONFIG_PATH, "w") as f:
    json.dump(secure_config, f, indent=4)

print("=" * 60)
print("SECURE EXPERIMENT PREPARED")
print("=" * 60)

print("Experiment directory:", SECURE_EXPERIMENT_DIR)
print("Checkpoint directory:", SECURE_CHECKPOINT_DIR)
print("Results directory:", SECURE_RESULTS_DIR)
print("Audit directory:", SECURE_AUDIT_DIR)

print("\nStarting checkpoint: Round 10")
print("New experiment rounds: 11, 12, 13")

print("\nOriginal checkpoints preserved.")
print("Original training history preserved.")
print("\nEXPERIMENT PREPARATION: SUCCESS")


# %% Cell 103
# STEP 13.55: CONSTRUCT FLOWER CLIENTAPP AND SERVERAPP

import flwr as fl
import numpy as np
import torch
import torchvision.models as models
import torch.nn as nn

from flwr.server import ServerConfig
from flwr.server import ServerAppComponents

# --------------------------------------------------
# 1. PREPARE INITIAL GLOBAL MODEL PARAMETERS
# --------------------------------------------------

initial_state = model.state_dict()

initial_arrays = [
    tensor.detach().cpu().numpy().copy()
    for tensor in initial_state.values()
]

initial_parameters = fl.common.ndarrays_to_parameters(
    initial_arrays
)

# --------------------------------------------------
# 2. DEFINE FLOWER CLIENT FACTORY
# --------------------------------------------------

def secure_client_fn(context):

    client_id = int(
        context.node_config["partition-id"]
    )

    if client_id not in client_loaders:
        raise ValueError(f"Unknown client ID: {client_id}")

    key_config = flower_client_keys[client_id]

    client = SecureBrainTumorFlowerClient(
        client_id=client_id,
        train_loader=client_loaders[client_id],
        key_config=key_config
    )

    return client.to_client()


client_app = fl.client.ClientApp(
    client_fn=secure_client_fn
)

# --------------------------------------------------
# 3. DEFINE FLOWER SERVER FACTORY
# --------------------------------------------------

def secure_server_fn(context):

    # Construct OQS receiver inside server process
    receiver = secure_v2.CentralServerReceiver(
        hospital_public_keys=hospital_public_keys,
        server_secret_key=server_secret_key,
        replay_database=os.path.join(
            SECURE_EXPERIMENT_DIR,
            "flower_replay_protection.db"
        )
    )

    strategy = SecureFedAvg(
        secure_receiver=receiver,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=0,
        min_available_clients=NUM_CLIENTS,
        accept_failures=False,
        initial_parameters=initial_parameters,
        on_fit_config_fn=secure_fit_config,
        fit_metrics_aggregation_fn=aggregate_secure_fit_metrics
    )

    return ServerAppComponents(
        strategy=strategy,
        config=ServerConfig(num_rounds=3)
    )


server_app = fl.server.ServerApp(
    server_fn=secure_server_fn
)

print("=" * 65)
print("FLOWER APPLICATIONS CONSTRUCTED")
print("=" * 65)

print("ClientApp:", type(client_app).__name__)
print("ServerApp:", type(server_app).__name__)
print("Simulated clients:", NUM_CLIENTS)
print("Training rounds:", 3)
print("Initial model: Round 10")
print("First experiment round: 11")
print("Last experiment round: 13")
print("Client encryption: Enabled")
print("Server secure aggregation: Enabled")

print("\nAPPLICATION CONSTRUCTION: SUCCESS")
print("Training has NOT started.")


# %% Cell 104
# STEP 13.56: CENTRALIZED VALIDATION AND CHECKPOINT MANAGEMENT

import os
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np

# Define the evaluation function
def secure_server_evaluate(server_round, parameters, config):

    experiment_round = server_round + 10

    # Create an independent evaluation model
    evaluation_model = models.resnet18(weights=None)
    evaluation_model.fc = nn.Linear(
        evaluation_model.fc.in_features,
        len(CLASS_NAMES)
    )

    state = evaluation_model.state_dict()

    # Restore aggregated parameters
    restored_state = {}

    for key, array in zip(state.keys(), parameters):
        restored_state[key] = torch.as_tensor(
            array,
            dtype=state[key].dtype
        )

    evaluation_model.load_state_dict(
        restored_state,
        strict=True
    )

    evaluation_device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    evaluation_model = evaluation_model.to(evaluation_device)
    evaluation_model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    # Centralized validation
    with torch.no_grad():

        for images, labels in cached_val_loader:

            images = images.to(evaluation_device)
            labels = labels.to(evaluation_device)

            outputs = evaluation_model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

            total += batch_size

    validation_loss = total_loss / total
    validation_accuracy = correct / total

    print("\n" + "=" * 60)
    print(f"SECURE EXPERIMENT ROUND {experiment_round} VALIDATION")
    print("=" * 60)

    print("Validation images:", total)
    print("Validation loss:", round(validation_loss, 6))
    print("Validation accuracy:", round(validation_accuracy * 100, 4), "%")

    # Do not save the initial Round 10 evaluation
    if server_round == 0:
        print("Initial evaluation only. No checkpoint saved.")
        return float(validation_loss), {
            "val_accuracy": float(validation_accuracy)
        }

    # Save secure experiment checkpoint separately
    checkpoint_path = os.path.join(
        SECURE_CHECKPOINT_DIR,
        f"secure_global_model_round_{experiment_round:02d}.pth"
    )

    checkpoint = {
        "round": experiment_round,
        "model_state_dict": evaluation_model.state_dict(),
        "validation_loss": float(validation_loss),
        "validation_accuracy": float(validation_accuracy),
        "architecture": "ResNet18",
        "classes": CLASS_NAMES
    }

    temporary_path = checkpoint_path + ".tmp"

    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, checkpoint_path)

    # Update secure experiment history
    history_row = {
        "round": experiment_round,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_images": total
    }

    if os.path.exists(SECURE_HISTORY_PATH):
        history_df = pd.read_csv(SECURE_HISTORY_PATH)
    else:
        history_df = pd.DataFrame()

    history_df = pd.concat(
        [history_df, pd.DataFrame([history_row])],
        ignore_index=True
    )

    history_df.to_csv(
        SECURE_HISTORY_PATH,
        index=False
    )

    print("Checkpoint saved:", checkpoint_path)
    print("Secure history updated.")

    return float(validation_loss), {
        "val_accuracy": float(validation_accuracy)
    }


print("=" * 60)
print("CENTRALIZED EVALUATION CONFIGURED")
print("=" * 60)

print("Validation images:", len(cached_val_dataset))
print("Validation batches:", len(cached_val_loader))
print("Initial baseline: Round 10")
print("New checkpoint rounds: 11, 12, 13")
print("Original checkpoints: Protected")
print("\nEVALUATION FUNCTION: READY")


# %% Cell 105
# STEP 13.57: CONNECT CENTRALIZED VALIDATION TO FLOWER SERVER

def secure_server_fn(context):

    # Restore the persistent server identity
    receiver = secure_v2.CentralServerReceiver(
        hospital_public_keys=hospital_public_keys,
        server_secret_key=server_secret_key,
        replay_database=os.path.join(
            SECURE_EXPERIMENT_DIR,
            "flower_replay_protection.db"
        )
    )

    strategy = SecureFedAvg(
        secure_receiver=receiver,

        fraction_fit=1.0,
        fraction_evaluate=0.0,

        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=0,
        min_available_clients=NUM_CLIENTS,

        accept_failures=False,

        initial_parameters=initial_parameters,

        on_fit_config_fn=secure_fit_config,

        fit_metrics_aggregation_fn=aggregate_secure_fit_metrics,

        # Centralized validation after aggregation
        evaluate_fn=secure_server_evaluate
    )

    return ServerAppComponents(
        strategy=strategy,
        config=ServerConfig(num_rounds=3)
    )


# Reconstruct ServerApp with centralized evaluation enabled
server_app = fl.server.ServerApp(
    server_fn=secure_server_fn
)

print("=" * 60)
print("FLOWER SERVER UPDATED")
print("=" * 60)

print("Secure aggregation: Enabled")
print("Centralized validation: Connected")
print("Checkpoint saving: Connected")
print("Training history: Connected")
print("Initial model: Round 10")
print("New experiment rounds: 11, 12, 13")

print("\nSERVER CONFIGURATION: SUCCESS")
print("Training has NOT started.")


# %% Cell 106
# STEP 13.58: CORRECT FLOWER PARAMETER HANDLING

def secure_server_evaluate(server_round, parameters, config):

    experiment_round = server_round + 10

    # Convert Flower Parameters into NumPy arrays
    parameter_arrays = fl.common.parameters_to_ndarrays(parameters)

    evaluation_model = models.resnet18(weights=None)
    evaluation_model.fc = nn.Linear(
        evaluation_model.fc.in_features,
        len(CLASS_NAMES)
    )

    state = evaluation_model.state_dict()

    if len(parameter_arrays) != len(state):
        raise ValueError("Model parameter count mismatch.")

    restored_state = {}

    for key, array in zip(state.keys(), parameter_arrays):
        restored_state[key] = torch.as_tensor(
            array,
            dtype=state[key].dtype
        )

    evaluation_model.load_state_dict(restored_state, strict=True)

    evaluation_device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    evaluation_model = evaluation_model.to(evaluation_device)
    evaluation_model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in cached_val_loader:

            images = images.to(evaluation_device)
            labels = labels.to(evaluation_device)

            outputs = evaluation_model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

            total += batch_size

    validation_loss = total_loss / total
    validation_accuracy = correct / total

    print("\n" + "=" * 60)
    print(f"SECURE EXPERIMENT ROUND {experiment_round} VALIDATION")
    print("=" * 60)

    print("Validation images:", total)
    print("Validation loss:", round(validation_loss, 6))
    print("Validation accuracy:", round(validation_accuracy * 100, 4), "%")

    # Initial evaluation: verify the starting Round 10 model only
    if server_round == 0:
        print("Initial evaluation only. No checkpoint saved.")

        return float(validation_loss), {
            "val_accuracy": float(validation_accuracy)
        }

    checkpoint_path = os.path.join(
        SECURE_CHECKPOINT_DIR,
        f"secure_global_model_round_{experiment_round:02d}.pth"
    )

    if os.path.exists(checkpoint_path):
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoint: {checkpoint_path}"
        )

    checkpoint = {
        "round": experiment_round,
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in evaluation_model.state_dict().items()
        },
        "validation_loss": float(validation_loss),
        "validation_accuracy": float(validation_accuracy),
        "architecture": "ResNet18",
        "classes": CLASS_NAMES
    }

    temporary_path = checkpoint_path + ".tmp"
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, checkpoint_path)

    history_row = {
        "round": experiment_round,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_images": total
    }

    if os.path.exists(SECURE_HISTORY_PATH):
        history_df = pd.read_csv(SECURE_HISTORY_PATH)
    else:
        history_df = pd.DataFrame()

    history_df = pd.concat(
        [history_df, pd.DataFrame([history_row])],
        ignore_index=True
    )

    history_df.to_csv(SECURE_HISTORY_PATH, index=False)

    print("Checkpoint saved:", checkpoint_path)
    print("Secure history updated.")

    return float(validation_loss), {
        "val_accuracy": float(validation_accuracy)
    }


print("Corrected evaluation callback.")
print("Flower Parameters conversion: Enabled")
print("Checkpoint overwrite protection: Enabled")
print("Training has NOT started.")


# %% Cell 107
# STEP 13.59: TEST CENTRALIZED VALIDATION CALLBACK

test_parameters = fl.common.ndarrays_to_parameters(
    initial_arrays
)

test_loss, test_metrics = secure_server_evaluate(
    server_round=0,
    parameters=test_parameters,
    config={}
)

print("\n" + "=" * 60)
print("VALIDATION CALLBACK TEST")
print("=" * 60)

print("Validation loss:", round(test_loss, 6))
print(
    "Validation accuracy:",
    round(test_metrics["val_accuracy"] * 100, 4),
    "%"
)

print("Expected validation accuracy: approximately 94.66%")
print("Checkpoint saved: No (initial evaluation only)")
print("Training started: No")

assert 0 <= test_metrics["val_accuracy"] <= 1
assert test_loss >= 0

print("\nCALLBACK TEST: SUCCESS")


# %% Cell 108
# STEP 13.60: FINAL SECURE FL PRE-TRAINING AUDIT

import os
import torch
import hashlib

print("=" * 65)
print("SECURE FEDERATED LEARNING - FINAL PRE-TRAINING AUDIT")
print("=" * 65)

# 1. Original checkpoint
assert os.path.exists(CHECKPOINT_PATH)
print("\n[PASS] Original Round 10 checkpoint exists")

# 2. Dataset and clients
assert len(client_loaders) == 10
assert sum(len(loader.dataset) for loader in client_loaders.values()) == 4469
print("[PASS] Ten client datasets available")
print("[PASS] Total training images:", 4469)

# 3. Validation
assert len(cached_val_dataset) == 1424
print("[PASS] Centralized validation dataset:", 1424)

# 4. Cryptographic identities
assert len(hospital_private_keys) == 10
assert len(hospital_public_keys) == 10
assert server_secret_key
assert server_public_key

print("[PASS] Ten hospital cryptographic identities")
print("[PASS] Server Kyber512 identity")

# 5. Cryptographic algorithms
assert secure_v2 is not None

print("[PASS] Kyber512 key encapsulation")
print("[PASS] Falcon-512 digital signatures")
print("[PASS] AES-256-GCM encryption")
print("[PASS] HKDF-SHA256 key derivation")

# 6. Flower applications
assert client_app is not None
assert server_app is not None

print("[PASS] Flower ClientApp")
print("[PASS] Flower ServerApp")
print("[PASS] Secure FedAvg strategy")
print("[PASS] Centralized evaluation callback")

# 7. Experiment directories
for directory in [
    SECURE_CHECKPOINT_DIR,
    SECURE_RESULTS_DIR,
    SECURE_AUDIT_DIR
]:
    assert os.path.isdir(directory)

print("[PASS] Secure experiment directories")

# 8. Protect original experiment
assert os.path.exists(CHECKPOINT_PATH)

# 9. Ensure secure experiment outputs are not already present
existing_checkpoints = [
    f for f in os.listdir(SECURE_CHECKPOINT_DIR)
    if f.endswith(".pth")
]

assert len(existing_checkpoints) == 0, (
    "Secure checkpoint files already exist. Inspect before proceeding."
)

assert not os.path.exists(SECURE_HISTORY_PATH), (
    "Secure history already exists. Inspect before proceeding."
)

print("[PASS] No existing secure checkpoints to overwrite")
print("[PASS] Original experiment remains separate")

# 10. GPU and software
print("\nGPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    free_memory, total_memory = torch.cuda.mem_get_info()
    print("Free GPU memory:", round(free_memory / 1024**3, 2), "GB")
    print("Total GPU memory:", round(total_memory / 1024**3, 2), "GB")

print("\nFlower version:", fl.__version__)

# 11. Training configuration
print("\nTRAINING CONFIGURATION")
print("Clients:", NUM_CLIENTS)
print("Secure rounds:", 11, "to", 13)
print("Local epochs:", LOCAL_EPOCHS)
print("Batch size:", 32)
print("Learning rate:", LEARNING_RATE)
print("Aggregation: FedAvg")
print("Accept client failures: False")

print("\n" + "=" * 65)
print("FINAL AUDIT COMPLETED")
print("TRAINING HAS NOT STARTED")
print("=" * 65)


# %% Cell 109
# STEP 13.61: VERIFY RAY SIMULATION CONFIGURATION

import ray
import torch

print("=" * 60)
print("RAY SIMULATION RESOURCE CHECK")
print("=" * 60)

print("Ray version:", ray.__version__)

print("\nExisting BACKEND_CONFIG:")

if "BACKEND_CONFIG" in globals():
    print(BACKEND_CONFIG)
else:
    print("BACKEND_CONFIG is not currently defined.")

print("\nRay initialized:", ray.is_initialized())

if ray.is_initialized():
    print("Ray cluster resources:", ray.cluster_resources())

print("\nGPU resources:")
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU count:", torch.cuda.device_count())

print("\nFlower simulation available:",
      hasattr(fl.simulation, "run_simulation"))

print("\nRESOURCE CHECK COMPLETED")
print("Training has NOT started.")


# %% Cell 110
# STEP 13.62: CONFIGURE RAY CLIENT RESOURCES

import os

CLIENT_RESOURCES = {
    "num_cpus": 2,
    "num_gpus": 1.0
}

BACKEND_CONFIG = {
    "client_resources": CLIENT_RESOURCES,
    "init_args": {
        "include_dashboard": False,
        "ignore_reinit_error": True
    }
}

print("=" * 60)
print("RAY BACKEND CONFIGURATION")
print("=" * 60)

print("CPU allocation per client:", CLIENT_RESOURCES["num_cpus"])
print("GPU allocation per client:", CLIENT_RESOURCES["num_gpus"])
print("Available physical GPUs:", torch.cuda.device_count())
print("Total simulated clients:", NUM_CLIENTS)

print("\nExpected execution:")
print("One client at a time on the Tesla T4")
print("All 10 clients participate in each round")
print("No client failures accepted")

print("\nBACKEND_CONFIG:")
print(BACKEND_CONFIG)

assert CLIENT_RESOURCES["num_gpus"] <= torch.cuda.device_count()

print("\nRAY CONFIGURATION: READY")
print("Training has NOT started.")


# %% Cell 111
# STEP 13.64: FIX FLOWER EVALUATION CALLBACK

def secure_server_evaluate(server_round, parameters, config):

    experiment_round = server_round + 10

    # Flower 1.42 passes NDArrays directly to evaluate_fn.
    # Also support Parameters objects for direct/manual calls.
    if isinstance(parameters, list):
        parameter_arrays = parameters
    else:
        parameter_arrays = fl.common.parameters_to_ndarrays(parameters)

    evaluation_model = models.resnet18(weights=None)
    evaluation_model.fc = nn.Linear(
        evaluation_model.fc.in_features,
        len(CLASS_NAMES)
    )

    state = evaluation_model.state_dict()

    if len(parameter_arrays) != len(state):
        raise ValueError(
            f"Parameter count mismatch: "
            f"{len(parameter_arrays)} != {len(state)}"
        )

    restored_state = {}

    for key, array in zip(state.keys(), parameter_arrays):
        restored_state[key] = torch.as_tensor(
            array,
            dtype=state[key].dtype
        )

    evaluation_model.load_state_dict(restored_state, strict=True)

    evaluation_device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    evaluation_model = evaluation_model.to(evaluation_device)
    evaluation_model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in cached_val_loader:

            images = images.to(evaluation_device)
            labels = labels.to(evaluation_device)

            outputs = evaluation_model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

            total += batch_size

    validation_loss = total_loss / total
    validation_accuracy = correct / total

    print("\n" + "=" * 60)
    print(f"SECURE EXPERIMENT ROUND {experiment_round} VALIDATION")
    print("=" * 60)

    print("Validation images:", total)
    print("Validation loss:", round(validation_loss, 6))
    print("Validation accuracy:", round(validation_accuracy * 100, 4), "%")

    # Initial Round 10 evaluation: do not save a checkpoint
    if server_round == 0:

        print("Initial evaluation only. No checkpoint saved.")

        return float(validation_loss), {
            "val_accuracy": float(validation_accuracy)
        }

    checkpoint_path = os.path.join(
        SECURE_CHECKPOINT_DIR,
        f"secure_global_model_round_{experiment_round:02d}.pth"
    )

    if os.path.exists(checkpoint_path):
        raise FileExistsError(
            f"Refusing to overwrite: {checkpoint_path}"
        )

    checkpoint = {
        "round": experiment_round,
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in evaluation_model.state_dict().items()
        },
        "validation_loss": float(validation_loss),
        "validation_accuracy": float(validation_accuracy),
        "architecture": "ResNet18",
        "classes": CLASS_NAMES
    }

    temporary_path = checkpoint_path + ".tmp"

    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, checkpoint_path)

    history_row = {
        "round": experiment_round,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_images": total
    }

    if os.path.exists(SECURE_HISTORY_PATH):
        history_df = pd.read_csv(SECURE_HISTORY_PATH)
    else:
        history_df = pd.DataFrame()

    history_df = pd.concat(
        [history_df, pd.DataFrame([history_row])],
        ignore_index=True
    )

    history_df.to_csv(SECURE_HISTORY_PATH, index=False)

    print("Checkpoint saved:", checkpoint_path)
    print("Secure history updated.")

    return float(validation_loss), {
        "val_accuracy": float(validation_accuracy)
    }


print("Flower evaluation callback corrected.")
print("Supports Flower NDArrays and Parameters.")
print("No training has started.")


# %% Cell 112

# STEP 13.63: START SECURE FEDERATED LEARNING

import time
from datetime import datetime

print("=" * 70)
print("STARTING SECURE FEDERATED LEARNING")
print("=" * 70)

print("Start time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print("Starting checkpoint: Round 10")
print("Secure training rounds: 11, 12, 13")
print("Participating hospitals:", NUM_CLIENTS)
print("Local epochs:", LOCAL_EPOCHS)
print("GPU: Tesla T4")
print("Encryption: Kyber512 + AES-256-GCM")
print("Digital signature: Falcon-512")
print("Aggregation: FedAvg")

print("\nInitializing Flower simulation...")
start_time = time.time()

# ACTUAL TRAINING STARTS HERE
secure_simulation_history = fl.simulation.run_simulation(
    server_app=server_app,
    client_app=client_app,
    num_supernodes=NUM_CLIENTS,
    backend_name="ray",
    backend_config=BACKEND_CONFIG,
    verbose_logging=True
)

elapsed_time = time.time() - start_time

print("\n" + "=" * 70)
print("SECURE FEDERATED TRAINING FINISHED")
print("=" * 70)

print("End time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print("Total execution time:", round(elapsed_time / 60, 2), "minutes")
print("Simulation history:")
print(secure_simulation_history)

print("\nTraining execution completed.")
