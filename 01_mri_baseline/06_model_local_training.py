# Extracted from Brain_Tumor_FL (1).ipynb, zero-based cells 39–51.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 39



# %% Cell 40
import torch
import torch.nn as nn
from torchvision import models

# Select computation device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load ImageNet-pretrained ResNet18
weights = models.ResNet18_Weights.DEFAULT

global_model = models.resnet18(weights=weights)

# Replace final fully connected layer
num_features = global_model.fc.in_features

global_model.fc = nn.Linear(
    num_features,
    len(CLASS_NAMES)
)

# Move model to GPU
global_model = global_model.to(DEVICE)

# Display model configuration
print("RESNET18 MODEL INITIALIZATION")
print("=" * 50)

print("Device:", DEVICE)
print("Architecture: ResNet18")
print("Pretrained weights: ImageNet")
print("Input channels: 3")
print("Input dimensions: 224 x 224")
print("Output classes:", len(CLASS_NAMES))
print("Classification layer:", global_model.fc)

print(
    "\nTotal parameters:",
    sum(p.numel() for p in global_model.parameters())
)

print(
    "Trainable parameters:",
    sum(p.numel() for p in global_model.parameters() if p.requires_grad)
)


# %% Cell 41
# Verify ResNet18 forward pass

global_model.eval()

dummy_input = torch.randn(4, 3, 224, 224).to(DEVICE)

with torch.no_grad():
    output = global_model(dummy_input)

print("MODEL FORWARD PASS VERIFICATION")
print("=" * 50)

print("Input shape:", tuple(dummy_input.shape))
print("Output shape:", tuple(output.shape))
print("Output device:", output.device)

assert output.shape == (4, 4)

print("\nSUCCESS: ResNet18 forward pass verified.")


# %% Cell 42
from torch.utils.data import DataLoader

BATCH_SIZE = 32
LOCAL_EPOCHS = 30
LEARNING_RATE = 0.01
MOMENTUM = 0.9

# Create a DataLoader for one client
client_0_loader = DataLoader(
    client_datasets[0],
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

print("LOCAL TRAINING CONFIGURATION")
print("=" * 50)

print("Batch size:", BATCH_SIZE)
print("Local epochs:", LOCAL_EPOCHS)
print("Learning rate:", LEARNING_RATE)
print("Momentum:", MOMENTUM)
print("Client 0 images:", len(client_datasets[0]))
print("Batches per epoch:", len(client_0_loader))

# Inspect one batch
images, labels = next(iter(client_0_loader))

print("\nBATCH VERIFICATION")
print("Image batch shape:", tuple(images.shape))
print("Label batch shape:", tuple(labels.shape))
print("Image tensor device:", images.device)
print("Labels:", labels.tolist())


# %% Cell 43
import copy
import torch
import torch.nn as nn
import torch.optim as optim

def train_local_model(model, train_loader, epochs=LOCAL_EPOCHS):

    model = copy.deepcopy(model).to(DEVICE)
    model.train()

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM
    )

    epoch_losses = []

    for epoch in range(epochs):

        running_loss = 0.0
        total_samples = 0

        for images, labels in train_loader:

            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

        epoch_loss = running_loss / total_samples
        epoch_losses.append(epoch_loss)

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Loss: {epoch_loss:.4f}"
            )

    return model, epoch_losses


# %% Cell 44
# Create a fresh DataLoader for Client 0

client_0_loader = DataLoader(
    client_datasets[0],
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

print("STARTING CLIENT 0 TRAINING TEST")
print("=" * 50)

# Run one local epoch
client_0_test_model, client_0_test_losses = train_local_model(
    model=global_model,
    train_loader=client_0_loader,
    epochs=1
)

print("\nLOCAL TRAINING TEST COMPLETED")
print("Initial model parameters:", sum(
    p.numel() for p in global_model.parameters()
))
print("Training loss:", round(client_0_test_losses[-1], 4))
print("GPU memory allocated:",
      round(torch.cuda.memory_allocated() / (1024 ** 2), 2), "MB")


# %% Cell 45
# Compare original and locally trained model parameters

original_parameters = list(global_model.parameters())
local_parameters = list(client_0_test_model.parameters())

changed_parameters = 0
total_parameter_difference = 0.0

for original, local in zip(original_parameters, local_parameters):

    difference = torch.sum(
        torch.abs(original.detach() - local.detach())
    ).item()

    if difference > 0:
        changed_parameters += 1

    total_parameter_difference += difference


print("LOCAL MODEL UPDATE VERIFICATION")
print("=" * 50)

print("Total parameter tensors:", len(original_parameters))
print("Changed parameter tensors:", changed_parameters)
print(
    "Total absolute parameter difference:",
    round(total_parameter_difference, 6)
)

assert changed_parameters > 0
assert total_parameter_difference > 0

print("\nSUCCESS: Local training updated model parameters.")


# %% Cell 46
import numpy as np

def get_model_parameters(model):
    """Convert PyTorch model parameters into NumPy arrays."""

    return [
        val.detach().cpu().numpy()
        for _, val in model.state_dict().items()
    ]


def set_model_parameters(model, parameters):
    """Load NumPy arrays into a PyTorch model."""

    state_dict = model.state_dict()

    new_state_dict = {
        key: torch.tensor(
            value,
            dtype=state_dict[key].dtype
        )
        for key, value in zip(state_dict.keys(), parameters)
    }

    model.load_state_dict(new_state_dict, strict=True)


# Test parameter extraction
initial_parameters = get_model_parameters(global_model)

print("FLOWER PARAMETER EXCHANGE VERIFICATION")
print("=" * 50)

print("Number of parameter arrays:", len(initial_parameters))
print("First parameter shape:", initial_parameters[0].shape)
print("Final parameter shape:", initial_parameters[-1].shape)

print(
    "Total parameter elements:",
    sum(array.size for array in initial_parameters)
)

assert len(initial_parameters) == len(global_model.state_dict())

print("\nSUCCESS: Model parameters extracted successfully.")


# %% Cell 47
# Create a fresh model with the same architecture
test_model = models.resnet18(weights=None)

test_model.fc = nn.Linear(
    test_model.fc.in_features,
    len(CLASS_NAMES)
)

# Extract parameters from the global model
parameters = get_model_parameters(global_model)

# Load parameters into the fresh model
set_model_parameters(test_model, parameters)

# Compare state dictionaries
original_state = global_model.state_dict()
restored_state = test_model.state_dict()

all_match = all(
    torch.equal(original_state[key].cpu(), restored_state[key].cpu())
    for key in original_state
)

print("MODEL PARAMETER ROUND-TRIP VERIFICATION")
print("=" * 50)

print("Original state entries:", len(original_state))
print("Restored state entries:", len(restored_state))
print("All model entries match:", all_match)

assert all_match

print("\nSUCCESS: Model parameters transferred without any differences.")


# %% Cell 48
import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
import copy

class BrainTumorFlowerClient(fl.client.NumPyClient):

    def __init__(self, client_id, train_loader):
        self.client_id = client_id
        self.train_loader = train_loader

        self.model = copy.deepcopy(global_model).to(DEVICE)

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

                images = images.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)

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


# %% Cell 49
# Centralized validation DataLoader

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print("CENTRAL VALIDATION CONFIGURATION")
print("=" * 50)

print("Validation images:", len(val_dataset))
print("Batch size:", BATCH_SIZE)
print("Validation batches:", len(val_loader))
print("Shuffle:", False)


# %% Cell 50
def evaluate_global_model(model, data_loader):

    model.eval()

    criterion = nn.CrossEntropyLoss(
        reduction="sum"
    )

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

    average_loss = total_loss / total_samples

    accuracy = (
        correct_predictions / total_samples
    ) * 100

    return average_loss, accuracy


print("Centralized validation function defined successfully.")


# %% Cell 51
# Evaluate the initial ImageNet-pretrained ResNet18 model

initial_val_loss, initial_val_accuracy = evaluate_global_model(
    global_model,
    val_loader
)

print("INITIAL MODEL VALIDATION RESULTS")
print("=" * 50)

print(f"Validation Loss: {initial_val_loss:.4f}")
print(f"Validation Accuracy: {initial_val_accuracy:.2f}%")

print("\nBaseline evaluation completed.")
