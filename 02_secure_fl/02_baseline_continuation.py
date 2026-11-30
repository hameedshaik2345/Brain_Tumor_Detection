# Extracted from FL_Training_Final (3).ipynb, zero-based cells 20–26.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 20
# ============================================
# STEP 24: FEDAVG CONFIGURATION
# ============================================

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import flwr as fl

# Original experiment configuration
NUM_CLIENTS = 10
LOCAL_EPOCHS = 30
LEARNING_RATE = 0.01
MOMENTUM = 0.9
BATCH_SIZE = 32

REMAINING_ROUNDS = 3

# Checkpoint and history paths
HISTORY_PATH = os.path.join(
    RESULTS_DIR,
    "federated_training_history.csv"
)

# Preserve existing history
training_history = history_df.to_dict("records")

# Preserve the complete model state dictionary
MODEL_STATE_KEYS = list(global_model.state_dict().keys())

# Convert complete model state into NumPy arrays
def get_model_parameters(model):
    state = model.state_dict()

    return [
        state[key].detach().cpu().numpy().copy()
        for key in MODEL_STATE_KEYS
    ]


# Load complete NumPy parameters into the model
def set_model_parameters(model, parameters):
    state = model.state_dict()

    if len(parameters) != len(MODEL_STATE_KEYS):
        raise ValueError("Model parameter count mismatch.")

    for key, value in zip(MODEL_STATE_KEYS, parameters):
        state[key] = torch.as_tensor(
            np.array(value, copy=True),
            dtype=state[key].dtype,
            device=state[key].device
        )

    model.load_state_dict(state, strict=True)


# Initial parameters from verified Round 7 model
initial_parameters = fl.common.ndarrays_to_parameters(
    get_model_parameters(global_model)
)

print("FEDAVG CONFIGURATION READY")
print("=" * 45)
print("Clients:", NUM_CLIENTS)
print("Local epochs:", LOCAL_EPOCHS)
print("Learning rate:", LEARNING_RATE)
print("Momentum:", MOMENTUM)
print("Batch size:", BATCH_SIZE)
print("Remaining rounds:", REMAINING_ROUNDS)
print("Model tensors:", len(MODEL_STATE_KEYS))
print("Initial checkpoint: Round 7")
print("Existing history entries:", len(training_history))


# %% Cell 21
# ============================================
# STEP 25: FEDERATED CLIENT IMPLEMENTATION
# ============================================

class BrainTumorFlowerClient(fl.client.NumPyClient):

    def __init__(self, client_id, train_loader):
        self.client_id = client_id
        self.train_loader = train_loader

        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            len(CLASS_NAMES)
        )

        self.model = self.model.to(DEVICE)

    def get_parameters(self, config):
        return get_model_parameters(self.model)

    def fit(self, parameters, config):

        # Receive global parameters
        set_model_parameters(self.model, parameters)

        self.model.train()

        optimizer = optim.SGD(
            self.model.parameters(),
            lr=LEARNING_RATE,
            momentum=MOMENTUM
        )

        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_samples = 0

        for epoch in range(LOCAL_EPOCHS):

            epoch_loss = 0.0
            epoch_samples = 0

            for images, labels in self.train_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                outputs = self.model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                batch_size = labels.size(0)

                epoch_loss += loss.item() * batch_size
                epoch_samples += batch_size

            total_loss += epoch_loss
            total_samples += epoch_samples

        average_loss = total_loss / total_samples

        print(
            f"Client {self.client_id} | "
            f"Samples: {total_samples} | "
            f"Average loss: {average_loss:.4f}"
        )

        return (
            get_model_parameters(self.model),
            len(self.train_loader.dataset),
            {"train_loss": float(average_loss)}
        )

    def evaluate(self, parameters, config):

        set_model_parameters(self.model, parameters)

        return 0.0, len(self.train_loader.dataset), {}


print("FEDERATED CLIENT CLASS CREATED")
print("=" * 45)
print("Client class:", BrainTumorFlowerClient.__name__)
print("Local epochs:", LOCAL_EPOCHS)
print("Optimizer: SGD")
print("Learning rate:", LEARNING_RATE)
print("Momentum:", MOMENTUM)
print("Parameter tensors:", len(MODEL_STATE_KEYS))


# %% Cell 22
# ============================================
# STEP 26: FEDAVG SERVER STRATEGY
# ============================================

def aggregate_fit_metrics(metrics):
    total_examples = sum(
        num_examples for num_examples, _ in metrics
    )

    weighted_loss = sum(
        num_examples * metric["train_loss"]
        for num_examples, metric in metrics
    ) / total_examples

    return {"train_loss": weighted_loss}


def server_evaluate_fn(server_round, parameters, config):

    # Flower round 1 = Experiment round 8
    actual_round = server_round + 7

    set_model_parameters(global_model, parameters)

    val_loss, val_accuracy = evaluate_global_model(
        global_model,
        cached_val_loader
    )

    accuracy_percentage = val_accuracy * 100

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"global_model_round_{actual_round:02d}.pth"
    )

    # Never overwrite an existing checkpoint
    if os.path.exists(checkpoint_path):
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}"
        )

    torch.save(
        {
            "round": actual_round,
            "model_state_dict": global_model.state_dict(),
            "validation_loss": val_loss,
            "validation_accuracy": accuracy_percentage,
            "class_names": CLASS_NAMES,
            "architecture": "ResNet18"
        },
        checkpoint_path
    )

    training_history.append(
        {
            "round": actual_round,
            "validation_loss": val_loss,
            "validation_accuracy": accuracy_percentage
        }
    )

    pd.DataFrame(training_history).to_csv(
        HISTORY_PATH,
        index=False
    )

    print("\n" + "=" * 50)
    print(f"EXPERIMENT ROUND {actual_round} RESULTS")
    print("=" * 50)
    print(f"Validation loss: {val_loss:.6f}")
    print(f"Validation accuracy: {accuracy_percentage:.4f}%")
    print(f"Checkpoint saved: {checkpoint_path}")
    print("=" * 50)

    return val_loss, {"accuracy": val_accuracy}


fedavg_strategy = fl.server.strategy.FedAvg(
    fraction_fit=1.0,
    fraction_evaluate=0.0,
    min_fit_clients=NUM_CLIENTS,
    min_evaluate_clients=0,
    min_available_clients=NUM_CLIENTS,
    initial_parameters=initial_parameters,
    evaluate_fn=server_evaluate_fn,
    fit_metrics_aggregation_fn=aggregate_fit_metrics,
    accept_failures=False
)

print("FEDAVG SERVER STRATEGY READY")
print("=" * 45)
print("Algorithm: FedAvg")
print("Clients per round:", NUM_CLIENTS)
print("Fit fraction:", 1.0)
print("Distributed evaluation: Disabled")
print("Centralized validation: Enabled")
print("Experiment rounds: 8, 9, 10")


# %% Cell 23
# ============================================
# STEP 27: SAFEGUARD INITIAL SERVER EVALUATION
# ============================================

def server_evaluate_fn(server_round, parameters, config):

    # Flower's initial evaluation: do not save or overwrite Round 7
    if server_round == 0:
        print("Initial evaluation: using verified Round 7 baseline.")

        return (
            round7_loss,
            {"accuracy": round7_accuracy}
        )

    # Flower round 1 = Experiment round 8
    actual_round = server_round + 7

    set_model_parameters(global_model, parameters)

    val_loss, val_accuracy = evaluate_global_model(
        global_model,
        cached_val_loader
    )

    accuracy_percentage = val_accuracy * 100

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"global_model_round_{actual_round:02d}.pth"
    )

    if os.path.exists(checkpoint_path):
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}"
        )

    torch.save(
        {
            "round": actual_round,
            "model_state_dict": global_model.state_dict(),
            "validation_loss": val_loss,
            "validation_accuracy": accuracy_percentage,
            "class_names": CLASS_NAMES,
            "architecture": "ResNet18"
        },
        checkpoint_path
    )

    training_history.append({
        "round": actual_round,
        "validation_loss": val_loss,
        "validation_accuracy": accuracy_percentage
    })

    pd.DataFrame(training_history).to_csv(
        HISTORY_PATH,
        index=False
    )

    print(f"\nEXPERIMENT ROUND {actual_round}")
    print(f"Validation loss: {val_loss:.6f}")
    print(f"Validation accuracy: {accuracy_percentage:.4f}%")
    print(f"Checkpoint saved: {checkpoint_path}")

    return val_loss, {"accuracy": val_accuracy}


# Rebuild strategy with corrected callback
fedavg_strategy = fl.server.strategy.FedAvg(
    fraction_fit=1.0,
    fraction_evaluate=0.0,
    min_fit_clients=NUM_CLIENTS,
    min_evaluate_clients=0,
    min_available_clients=NUM_CLIENTS,
    initial_parameters=initial_parameters,
    evaluate_fn=server_evaluate_fn,
    fit_metrics_aggregation_fn=aggregate_fit_metrics,
    accept_failures=False
)

print("INITIAL EVALUATION SAFEGUARD READY")
print("Round 0: Round 7 baseline only")
print("Round 1: Saves Round 8")
print("Round 2: Saves Round 9")
print("Round 3: Saves Round 10")


# %% Cell 24
# ============================================
# STEP 28: CREATE FLOWER CLIENT AND SERVER APPS
# ============================================

from flwr.app import Context
from flwr.server import ServerConfig
from flwr.server import ServerAppComponents

# Map Flower simulation nodes to our 10 client partitions
def client_fn(context: Context):

    client_id = int(context.node_config["partition-id"])

    if client_id not in client_loaders:
        raise ValueError(f"Invalid client ID: {client_id}")

    print(f"Initializing Flower Client {client_id}")

    client = BrainTumorFlowerClient(
        client_id=client_id,
        train_loader=client_loaders[client_id]
    )

    return client.to_client()


# Create Flower ClientApp
client_app = fl.client.ClientApp(
    client_fn=client_fn
)


# Configure the Flower server
def server_fn(context: Context):

    return ServerAppComponents(
        strategy=fedavg_strategy,
        config=ServerConfig(
            num_rounds=REMAINING_ROUNDS
        )
    )


# Create Flower ServerApp
server_app = fl.server.ServerApp(
    server_fn=server_fn
)


print("FLOWER APPLICATIONS CREATED")
print("=" * 45)
print("ClientApp:", type(client_app).__name__)
print("ServerApp:", type(server_app).__name__)
print("Client partitions:", len(client_loaders))
print("Simulation rounds:", REMAINING_ROUNDS)
print("Experiment rounds: 8, 9, 10")


# %% Cell 25
# ============================================
# STEP 29: SIMULATION RESOURCE CONFIGURATION
# ============================================

# Ray client resource allocation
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

# Verify existing checkpoints
print("CHECKPOINT PROTECTION")
print("=" * 45)

for round_num in range(11):
    path = os.path.join(
        CHECKPOINT_DIR,
        f"global_model_round_{round_num:02d}.pth"
    )

    exists = os.path.exists(path)

    if round_num <= 7 and not exists:
        raise FileNotFoundError(path)

    if round_num >= 8 and exists:
        raise FileExistsError(
            f"Round {round_num} already exists: {path}"
        )

    print(f"Round {round_num}:",
          "Available" if exists else "Pending")

# Verify history
assert len(training_history) == 8
assert [int(row["round"]) for row in training_history] == list(range(8))

# Verify client partitions
assert len(client_loaders) == NUM_CLIENTS
assert sum(
    len(loader.dataset) for loader in client_loaders.values()
) == len(train_dataset)

# Verify GPU resources
free_memory, total_memory = torch.cuda.mem_get_info()

print("\nRESOURCE VERIFICATION")
print("=" * 45)
print("GPU:", torch.cuda.get_device_name(0))
print("GPU memory total:", round(total_memory / 1024**3, 2), "GB")
print("GPU memory free:", round(free_memory / 1024**3, 2), "GB")
print("Client CPU allocation:", CLIENT_RESOURCES["num_cpus"])
print("Client GPU allocation:", CLIENT_RESOURCES["num_gpus"])
print("Clients:", NUM_CLIENTS)
print("Rounds remaining:", REMAINING_ROUNDS)

print("\nALL PREFLIGHT CHECKS PASSED")


# %% Cell 26
# ============================================
# STEP 30: RESUME FEDERATED TRAINING
# ROUNDS 8, 9 AND 10
# ============================================

import time

print("=" * 60)
print("STARTING FEDERATED LEARNING")
print("=" * 60)

print("Starting checkpoint: Round 7")
print("Target rounds: 8, 9, 10")
print("Algorithm: FedAvg")
print("Clients: 10")
print("Local epochs: 30")
print("GPU: Tesla T4")

training_start_time = time.time()

# Start Flower simulation
fl.simulation.run_simulation(
    server_app=server_app,
    client_app=client_app,
    num_supernodes=NUM_CLIENTS,
    backend_name="ray",
    backend_config=BACKEND_CONFIG,
    verbose_logging=True
)

training_end_time = time.time()

total_training_time = (
    training_end_time - training_start_time
)

print("\n" + "=" * 60)
print("FEDERATED TRAINING SIMULATION FINISHED")
print("=" * 60)

print(
    "Total execution time:",
    round(total_training_time / 60, 2),
    "minutes"
)
