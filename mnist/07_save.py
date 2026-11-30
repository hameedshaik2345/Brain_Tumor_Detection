import os
import torch
import json

# Create project folder
project_path = "mnist_output"
os.makedirs(project_path, exist_ok=True)

# Save trained model
torch.save(
    model.state_dict(),
    os.path.join(project_path, "resnet18_mnist.pth")
)

# Save training history and test results
results = {
    "epochs": EPOCHS,
    "train_accuracy": history["train_accuracy"],
    "validation_accuracy": history["val_accuracy"],
    "train_loss": history["train_loss"],
    "validation_loss": history["val_loss"],
    "test_accuracy": test_accuracy,
    "test_loss": test_loss
}

with open(os.path.join(project_path, "results.json"), "w") as f:
    json.dump(results, f, indent=4)

print("Project files saved successfully!")
print("Location:", project_path)
print(os.listdir(project_path))
