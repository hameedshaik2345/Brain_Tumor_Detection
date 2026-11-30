import torchvision.models as models

# Create ResNet18 from scratch
model = models.resnet18(weights=None)

# Change input layer from 3 channels to 1 channel
model.conv1 = nn.Conv2d(
    in_channels=1,
    out_channels=64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)

# Change output layer to 10 digit classes
model.fc = nn.Linear(
    model.fc.in_features,
    10
)

# Move model to GPU
model = model.to(device)

print("RESNET18 MODEL CREATED")
print("======================")
print("Architecture: ResNet18")
print("Input channels: 1 (Grayscale)")
print("Output classes: 10")
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Device:", next(model.parameters()).device)

# Loss function
criterion = nn.CrossEntropyLoss()

# Optimizer
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9
)

# Training configuration
EPOCHS = 5
LEARNING_RATE = 0.01
MOMENTUM = 0.9

print("TRAINING CONFIGURATION")
print("======================")
print("Epochs:", EPOCHS)
print("Optimizer: SGD")
print("Learning rate:", LEARNING_RATE)
print("Momentum:", MOMENTUM)
print("Loss function: CrossEntropyLoss")
print("Batch size:", BATCH_SIZE)
