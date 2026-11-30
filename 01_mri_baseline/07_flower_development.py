# Extracted from Brain_Tumor_FL (1).ipynb, zero-based cells 52–84.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 52
# Federated Learning Configuration

NUM_CLIENTS = 10
NUM_ROUNDS = 20

LOCAL_EPOCHS = 30
BATCH_SIZE = 32

LEARNING_RATE = 0.01
MOMENTUM = 0.9

FRACTION_FIT = 1.0
FRACTION_EVALUATE = 0.0

MIN_FIT_CLIENTS = NUM_CLIENTS
MIN_AVAILABLE_CLIENTS = NUM_CLIENTS

print("FEDERATED LEARNING CONFIGURATION")
print("=" * 50)

print("Framework: Flower")
print("Strategy: FedAvg")
print("Number of clients:", NUM_CLIENTS)
print("Communication rounds:", NUM_ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Optimizer: SGD")
print("Learning rate:", LEARNING_RATE)
print("Momentum:", MOMENTUM)
print("Client participation:", FRACTION_FIT * 100, "%")
print("Evaluation: Centralized validation")


# %% Cell 53
# Create DataLoaders for all 10 federated clients

client_loaders = {}

for client_id in range(NUM_CLIENTS):

    client_loaders[client_id] = DataLoader(
        client_datasets[client_id],
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

print("FEDERATED CLIENT LOADERS")
print("=" * 50)

for client_id, loader in client_loaders.items():
    print(
        f"Client {client_id}: "
        f"{len(loader.dataset)} images | "
        f"{len(loader)} batches"
    )

print("\nTotal clients:", len(client_loaders))
print(
    "Total training images:",
    sum(len(loader.dataset) for loader in client_loaders.values())
)


# %% Cell 54
def client_fn(context: fl.common.Context):

    client_id = int(context.node_config["partition-id"])

    train_loader = client_loaders[client_id]

    client = BrainTumorFlowerClient(
        client_id=client_id,
        train_loader=train_loader
    )

    return client.to_client()


print("Flower client initialization function defined.")


# %% Cell 55
# Configure the Federated Averaging strategy

strategy = fl.server.strategy.FedAvg(
    fraction_fit=FRACTION_FIT,
    fraction_evaluate=FRACTION_EVALUATE,

    min_fit_clients=MIN_FIT_CLIENTS,
    min_evaluate_clients=0,
    min_available_clients=MIN_AVAILABLE_CLIENTS,

    initial_parameters=fl.common.ndarrays_to_parameters(
        get_model_parameters(global_model)
    ),

    evaluate_fn=None
)

print("FLOWER FEDAVG STRATEGY CONFIGURATION")
print("=" * 50)

print("Strategy: FedAvg")
print("Client participation:", FRACTION_FIT * 100, "%")
print("Minimum fit clients:", MIN_FIT_CLIENTS)
print("Minimum available clients:", MIN_AVAILABLE_CLIENTS)
print("Initial global parameters: Loaded")
print("Centralized validation: To be connected")


# %% Cell 56
def server_evaluate_fn(server_round, parameters, config):

    # Load aggregated parameters into the global model
    set_model_parameters(global_model, parameters)

    # Evaluate on centralized validation data
    val_loss, val_accuracy = evaluate_global_model(
        global_model,
        val_loader
    )

    print(
        f"Round {server_round} | "
        f"Validation Loss: {val_loss:.4f} | "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

    return val_loss, {
        "accuracy": val_accuracy
    }


# Reconfigure FedAvg with centralized evaluation

strategy = fl.server.strategy.FedAvg(
    fraction_fit=FRACTION_FIT,
    fraction_evaluate=FRACTION_EVALUATE,
    min_fit_clients=MIN_FIT_CLIENTS,
    min_evaluate_clients=0,
    min_available_clients=MIN_AVAILABLE_CLIENTS,
    initial_parameters=fl.common.ndarrays_to_parameters(
        get_model_parameters(global_model)
    ),
    evaluate_fn=server_evaluate_fn
)

print("Centralized evaluation connected to FedAvg.")


# %% Cell 57
import flwr as fl

print("FLOWER SIMULATION API AUDIT")
print("=" * 50)

print("Flower version:", fl.__version__)

print(
    "Simulation module available:",
    hasattr(fl, "simulation")
)

if hasattr(fl, "simulation"):
    print(
        "start_simulation available:",
        hasattr(fl.simulation, "start_simulation")
    )

    print(
        "run_simulation available:",
        hasattr(fl.simulation, "run_simulation")
    )

print("\nSimulation API audit completed.")


# %% Cell 58
import torch
import os

# Simulation resource configuration
CLIENT_RESOURCES = {
    "num_cpus": 2,
    "num_gpus": 0.1
}

print("SIMULATION RESOURCE CONFIGURATION")
print("=" * 50)

print("GPU:", torch.cuda.get_device_name(0))
print("CUDA available:", torch.cuda.is_available())
print("GPU memory:", round(
    torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2
), "GB")

print("CPUs per client:", CLIENT_RESOURCES["num_cpus"])
print("GPU fraction per client:", CLIENT_RESOURCES["num_gpus"])

print("\nSimulation resources configured.")


# %% Cell 59
# Use one GPU at a time for stable simulation
CLIENT_RESOURCES = {
    "num_cpus": 2,
    "num_gpus": 1.0
}

# Recreate client DataLoaders with no nested worker processes
client_loaders = {}

for client_id in range(NUM_CLIENTS):
    client_loaders[client_id] = DataLoader(
        client_datasets[client_id],
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

print("UPDATED SIMULATION CONFIGURATION")
print("=" * 50)
print("GPU:", torch.cuda.get_device_name(0))
print("GPU allocation per active client:", CLIENT_RESOURCES["num_gpus"])
print("CPU allocation per client:", CLIENT_RESOURCES["num_cpus"])
print("Concurrent GPU clients: 1")
print("Client DataLoaders:", len(client_loaders))
print("DataLoader workers: 0")


# %% Cell 60
class BrainTumorFlowerClient(fl.client.NumPyClient):

    def __init__(self, client_id, train_loader):

        self.client_id = client_id
        self.train_loader = train_loader

        # Create an independent ResNet18 model
        self.model = models.resnet18(weights=None)

        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            len(CLASS_NAMES)
        )

        self.model = self.model.to(DEVICE)

        self.criterion = nn.CrossEntropyLoss()

    def get_parameters(self, config):
        return get_model_parameters(self.model)

    def fit(self, parameters, config):

        set_model_parameters(self.model, parameters)
        self.model.train()

        optimizer = optim.SGD(
            self.model.parameters(),
            lr=LEARNING_RATE,
            momentum=MOMENTUM
        )

        epochs = config.get("local_epochs", LOCAL_EPOCHS)

        for epoch in range(epochs):

            running_loss = 0.0
            total_samples = 0

            for images, labels in self.train_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                running_loss += loss.item() * labels.size(0)
                total_samples += labels.size(0)

        average_loss = running_loss / total_samples

        print(
            f"Client {self.client_id} | "
            f"Training Loss: {average_loss:.4f}"
        )

        return (
            get_model_parameters(self.model),
            len(self.train_loader.dataset),
            {"train_loss": float(average_loss)}
        )

    def evaluate(self, parameters, config):

        set_model_parameters(self.model, parameters)

        return 0.0, len(self.train_loader.dataset), {}


print("Independent Flower client model class defined.")


# %% Cell 61
import flwr as fl

print("FLOWER APPLICATION API AUDIT")
print("=" * 50)

print("Flower version:", fl.__version__)

print(
    "ClientApp available:",
    hasattr(fl.client, "ClientApp")
)

print(
    "ServerApp available:",
    hasattr(fl.server, "ServerApp")
)

print(
    "ServerAppComponents available:",
    hasattr(fl.server, "ServerAppComponents")
)

print(
    "FedAvg available:",
    hasattr(fl.server.strategy, "FedAvg")
)

assert hasattr(fl.client, "ClientApp")
assert hasattr(fl.server, "ServerApp")
assert hasattr(fl.server, "ServerAppComponents")

print("\nSUCCESS: Required Flower application APIs are available.")


# %% Cell 62
import inspect
import flwr as fl

print("FLOWER APPLICATION COMPONENTS")
print("=" * 55)

print("\nClientApp signature:")
print(inspect.signature(fl.client.ClientApp))

print("\nServerApp signature:")
print(inspect.signature(fl.server.ServerApp))

print("\nFedAvg signature:")
print(inspect.signature(fl.server.strategy.FedAvg))

print("\nFlower simulation function:")

if hasattr(fl.simulation, "run_simulation"):
    print(inspect.signature(fl.simulation.run_simulation))


# %% Cell 63
# Create Flower ClientApp

client_app = fl.client.ClientApp(
    client_fn=client_fn
)

print("FLOWER CLIENT APP INITIALIZED")
print("=" * 50)

print("ClientApp:", type(client_app).__name__)
print("Client implementation:", "BrainTumorFlowerClient")
print("Number of simulated clients:", NUM_CLIENTS)

print("\nClientApp created successfully.")


# %% Cell 64
# Configure Flower server

server_config = fl.server.ServerConfig(
    num_rounds=NUM_ROUNDS
)

server_app = fl.server.ServerApp(
    config=server_config,
    strategy=strategy
)

print("FLOWER SERVER APP INITIALIZED")
print("=" * 50)

print("ServerApp:", type(server_app).__name__)
print("Aggregation strategy: FedAvg")
print("Communication rounds:", NUM_ROUNDS)
print("Participating clients:", NUM_CLIENTS)
print("Centralized validation: Enabled")

print("\nServerApp created successfully.")


# %% Cell 65
from flwr.server import ServerApp
from flwr.server import ServerAppComponents
from flwr.server import ServerConfig

def server_fn(context: fl.common.Context):

    server_config = ServerConfig(
        num_rounds=NUM_ROUNDS
    )

    return ServerAppComponents(
        strategy=strategy,
        server_config=server_config
    )


server_app = ServerApp(
    server_fn=server_fn
)

print("FLOWER SERVER APP INITIALIZED")
print("=" * 50)

print("ServerApp:", type(server_app).__name__)
print("Aggregation strategy: FedAvg")
print("Communication rounds:", NUM_ROUNDS)
print("Participating clients:", NUM_CLIENTS)
print("Centralized validation: Enabled")

print("\nServerApp created using the recommended API.")


# %% Cell 66
# Flower simulation backend configuration

BACKEND_CONFIG = {
    "client_resources": CLIENT_RESOURCES,
    "init_args": {
        "include_dashboard": False,
        "ignore_reinit_error": True
    }
}

print("FLOWER SIMULATION BACKEND")
print("=" * 50)

print("Backend: Ray")
print("Number of clients:", NUM_CLIENTS)
print("CPU resources per client:", CLIENT_RESOURCES["num_cpus"])
print("GPU resources per client:", CLIENT_RESOURCES["num_gpus"])
print("Dashboard:", "Disabled")

print("\nSimulation backend configured.")


# %% Cell 67
# Inspect Flower simulation client partition configuration

print("CLIENT PARTITION MAPPING AUDIT")
print("=" * 50)

print("Expected clients:", NUM_CLIENTS)
print("Available client loaders:", len(client_loaders))

for client_id in range(NUM_CLIENTS):

    loader = client_loaders.get(client_id)

    assert loader is not None

    print(
        f"Partition {client_id} -> "
        f"{len(loader.dataset)} training images"
    )

assert set(client_loaders.keys()) == set(range(NUM_CLIENTS))

print("\nSUCCESS: All 10 client partitions are mapped.")


# %% Cell 68
import inspect
from flwr.app import Context

print("FLOWER CONTEXT INSPECTION")
print("=" * 50)

print("Context class:", Context)

print("\nContext constructor:")
print(inspect.signature(Context))

print("\nClient function signature:")
print(inspect.signature(client_fn))

print("\nAvailable Context attributes:")
print([
    attribute
    for attribute in dir(Context)
    if not attribute.startswith("_")
])

print("\nContext inspection completed.")


# %% Cell 69
from dataclasses import fields

print("FLOWER CONTEXT FIELD AUDIT")
print("=" * 50)

for field in fields(Context):
    print(f"{field.name}: {field.type}")

print("\nExpected partition configuration:")
print({
    "partition-id": "Client partition ID",
    "num-partitions": NUM_CLIENTS
})

print("\nContext field audit completed.")


# %% Cell 70
def client_fn(context: fl.common.Context):

    client_id = int(context.node_config["partition-id"])

    train_loader = client_loaders[client_id]

    client = BrainTumorFlowerClient(
        client_id=client_id,
        train_loader=train_loader
    )

    return client.to_client()


# %% Cell 71
def smoke_test_fit_config(server_round):

    return {
        "local_epochs": 1
    }


smoke_strategy = fl.server.strategy.FedAvg(
    fraction_fit=1.0,
    fraction_evaluate=0.0,
    min_fit_clients=NUM_CLIENTS,
    min_evaluate_clients=0,
    min_available_clients=NUM_CLIENTS,

    initial_parameters=fl.common.ndarrays_to_parameters(
        get_model_parameters(global_model)
    ),

    on_fit_config_fn=smoke_test_fit_config,

    evaluate_fn=server_evaluate_fn
)

print("SMOKE TEST CONFIGURATION")
print("=" * 50)
print("Simulated clients:", NUM_CLIENTS)
print("Communication rounds: 1")
print("Local epochs: 1")
print("Aggregation: FedAvg")
print("Validation: Centralized")

print("\nSmoke test configuration ready.")


# %% Cell 72
def smoke_test_server_fn(context: fl.common.Context):

    return fl.server.ServerAppComponents(
        strategy=smoke_strategy,
        server_config=fl.server.ServerConfig(
            num_rounds=1
        )
    )


smoke_server_app = fl.server.ServerApp(
    server_fn=smoke_test_server_fn
)

print("SMOKE TEST SERVER APP")
print("=" * 50)
print("ServerApp:", type(smoke_server_app).__name__)
print("Communication rounds: 1")
print("Local epochs: 1")
print("Strategy: FedAvg")

print("\nSmoke-test server initialized.")


# %% Cell 73
# Configure the one-round federated learning smoke-test server

def smoke_test_server_fn(context: fl.common.Context):
    return fl.server.ServerAppComponents(
        strategy=smoke_strategy,
        config=fl.server.ServerConfig(num_rounds=1)
    )


# Create the smoke-test ServerApp
smoke_server_app = fl.server.ServerApp(
    server_fn=smoke_test_server_fn
)

print("Smoke-test ServerApp configured successfully.")
print("Smoke-test rounds:", 1)
print("Smoke-test local epochs:", 1)
print("Number of clients:", NUM_CLIENTS)


# %% Cell 74
print("STARTING FEDERATED LEARNING SMOKE TEST")
print("=" * 55)

smoke_result = fl.simulation.run_simulation(
    server_app=smoke_server_app,
    client_app=client_app,
    num_supernodes=NUM_CLIENTS,
    backend_name="ray",
    backend_config=BACKEND_CONFIG,
    verbose_logging=True
)

print("\nSMOKE TEST EXECUTION FINISHED.")


# %% Cell 75
# Restore the original pretrained ResNet18 parameters
# so the full experiment starts from the same baseline.

set_model_parameters(global_model, initial_parameters)

# Verify that the restored model matches the original parameters
restored_parameters = get_model_parameters(global_model)

parameters_match = all(
    np.array_equal(original, restored)
    for original, restored in zip(initial_parameters, restored_parameters)
)

print("Original pretrained parameters restored:", parameters_match)
print("Number of parameter arrays:", len(restored_parameters))
print("Full experiment rounds:", NUM_ROUNDS)
print("Local epochs per round:", LOCAL_EPOCHS)
print("Number of clients:", NUM_CLIENTS)


# %% Cell 76
# Full Federated Learning configuration

def full_fit_config(server_round):
    return {
        "local_epochs": LOCAL_EPOCHS
    }


strategy = fl.server.strategy.FedAvg(
    fraction_fit=FRACTION_FIT,
    fraction_evaluate=FRACTION_EVALUATE,
    min_fit_clients=MIN_FIT_CLIENTS,
    min_evaluate_clients=0,
    min_available_clients=MIN_AVAILABLE_CLIENTS,
    initial_parameters=fl.common.ndarrays_to_parameters(
        initial_parameters
    ),
    on_fit_config_fn=full_fit_config,
    evaluate_fn=server_evaluate_fn
)

print("Full FedAvg strategy configured successfully.")
print("Communication rounds:", NUM_ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)
print("Participating clients:", NUM_CLIENTS)


# %% Cell 77
# Configure the full Federated Learning server

def full_server_fn(context: fl.common.Context):
    return fl.server.ServerAppComponents(
        strategy=strategy,
        config=fl.server.ServerConfig(
            num_rounds=NUM_ROUNDS
        )
    )


# Create the full-training ServerApp
server_app = fl.server.ServerApp(
    server_fn=full_server_fn
)

print("Full-training ServerApp configured successfully.")
print("Communication rounds:", NUM_ROUNDS)
print("Clients per round:", NUM_CLIENTS)
print("Local epochs per client:", LOCAL_EPOCHS)


# %% Cell 78
# Recreate 10 approximately IID client partitions
# while keeping each group entirely within one client.

from sklearn.model_selection import StratifiedGroupKFold

NUM_CLIENTS = 10

client_splitter = StratifiedGroupKFold(
    n_splits=NUM_CLIENTS,
    shuffle=True,
    random_state=42
)

client_partitions = {}

for client_id, (_, client_indices) in enumerate(
    client_splitter.split(
        train_df,
        train_df["label"],
        groups=train_df["group_id"]
    )
):
    client_partitions[client_id] = train_df.iloc[
        client_indices
    ].reset_index(drop=True)

# Verify the reconstructed partitions
total_records = sum(
    len(client_df)
    for client_df in client_partitions.values()
)

print("CLIENT PARTITIONS RECREATED")
print("=" * 55)

for client_id, client_df in client_partitions.items():
    print(
        f"Client {client_id}: {len(client_df)} images | "
        f"Classes: {client_df['label'].value_counts().to_dict()}"
    )

print("=" * 55)
print("Total assigned records:", total_records)
print("Original training records:", len(train_df))
print("All records assigned exactly once:", total_records == len(train_df))


# %% Cell 79
# Create DataLoaders for all 10 federated clients

client_loaders = {}

for client_id, client_df in client_partitions.items():

    client_dataset = BrainTumorDataset(
        client_df,
        transform=image_transform
    )

    client_loaders[client_id] = DataLoader(
        client_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

print("CLIENT DATALOADERS CREATED")
print("=" * 50)

for client_id, loader in client_loaders.items():
    print(
        f"Client {client_id}: "
        f"{len(loader.dataset)} images | "
        f"{len(loader)} batches"
    )

print("=" * 50)

print(
    "Total client images:",
    sum(len(loader.dataset) for loader in client_loaders.values())
)

print(
    "All entries are DataLoaders:",
    all(isinstance(loader, DataLoader)
        for loader in client_loaders.values())
)


# %% Cell 80
# FINAL FEDERATED LEARNING PRE-TRAINING CHECK

print("=" * 60)
print("FEDERATED LEARNING — PRE-TRAINING CHECK")
print("=" * 60)

print("GPU available:", torch.cuda.is_available())
print("GPU device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

print("\nDataset sizes:")
print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Testing:", len(test_dataset))

print("\nFederated configuration:")
print("Clients:", NUM_CLIENTS)
print("Communication rounds:", NUM_ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Momentum:", MOMENTUM)

print("\nClient DataLoader checks:")
print("Number of clients:", len(client_loaders))
print(
    "All clients have valid DataLoaders:",
    all(isinstance(loader, DataLoader)
        for loader in client_loaders.values())
)
print(
    "Total client images:",
    sum(len(loader.dataset) for loader in client_loaders.values())
)

print("\nOriginal pretrained parameters restored:",
      all(
          np.array_equal(a, b)
          for a, b in zip(
              initial_parameters,
              get_model_parameters(global_model)
          )
      ))

print("\nValidation and test datasets remain separate:",
      len(val_dataset) == len(val_df) and len(test_dataset) == len(test_df))

print("\nPRE-TRAINING CHECK COMPLETED")
print("=" * 60)


# %% Cell 81
NUM_ROUNDS = 10
LOCAL_EPOCHS = 30

print("Communication rounds:", NUM_ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)


# %% Cell 82
# Import Flower and required libraries

import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

print("Flower version:", fl.__version__)
print("Flower imported successfully:", fl is not None)
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())


# %% Cell 83
# ============================================================
# FEDERATED LEARNING CONFIGURATION
# ============================================================

NUM_CLIENTS = 10
NUM_ROUNDS = 10
LOCAL_EPOCHS = 30

BATCH_SIZE = 32
LEARNING_RATE = 0.01
MOMENTUM = 0.9

FRACTION_FIT = 1.0
FRACTION_EVALUATE = 0.0

MIN_FIT_CLIENTS = NUM_CLIENTS
MIN_AVAILABLE_CLIENTS = NUM_CLIENTS

print("FEDERATED CONFIGURATION")
print("=" * 45)

print("Clients:", NUM_CLIENTS)
print("Communication rounds:", NUM_ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Momentum:", MOMENTUM)
print("Fraction fit:", FRACTION_FIT)
print("Fraction evaluate:", FRACTION_EVALUATE)
print("Minimum fit clients:", MIN_FIT_CLIENTS)
print("Minimum available clients:", MIN_AVAILABLE_CLIENTS)

print("=" * 45)


# %% Cell 84
# Check whether essential FL components are available

required_variables = [
    "global_model",
    "initial_parameters",
    "client_loaders",
    "server_evaluate_fn",
    "client_app",
    "get_model_parameters",
    "set_model_parameters",
    "DEVICE",
    "BACKEND_CONFIG"
]

print("EXPERIMENT COMPONENT AUDIT")
print("=" * 50)

for name in required_variables:
    exists = name in globals()
    print(f"{name}: {'AVAILABLE' if exists else 'MISSING'}")

print("=" * 50)
