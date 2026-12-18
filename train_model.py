
import os
import copy
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms, models


# -------------------- SETTINGS --------------------

DATA_DIR = "dataset/dataset-resized/dataset-resized"
MODEL_PATH = "models/waste_classifier.pth"

BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.0001
PATIENCE = 4

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -------------------- IMAGE TRANSFORMS --------------------

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -------------------- LOAD DATASET --------------------

train_dataset = datasets.ImageFolder(
    root=DATA_DIR,
    transform=train_transform
)

test_dataset = datasets.ImageFolder(
    root=DATA_DIR,
    transform=test_transform
)

classes = train_dataset.classes
targets = np.array(train_dataset.targets)

print("Categories:", classes)
print("Total images:", len(train_dataset))


# -------------------- STRATIFIED DATA SPLIT --------------------

train_indices = []
val_indices = []
test_indices = []

for class_id in range(len(classes)):
    class_indices = np.where(targets == class_id)[0].copy()
    np.random.shuffle(class_indices)

    total = len(class_indices)

    train_end = int(0.8 * total)
    val_end = int(0.9 * total)

    train_indices.extend(class_indices[:train_end])
    val_indices.extend(class_indices[train_end:val_end])
    test_indices.extend(class_indices[val_end:])

np.random.shuffle(train_indices)
np.random.shuffle(val_indices)
np.random.shuffle(test_indices)

train_subset = Subset(train_dataset, train_indices)
val_subset = Subset(test_dataset, val_indices)
test_subset = Subset(test_dataset, test_indices)

print("Training images:", len(train_subset))
print("Validation images:", len(val_subset))
print("Testing images:", len(test_subset))


# -------------------- BALANCED SAMPLING --------------------

train_targets = targets[train_indices]

class_counts = np.bincount(
    train_targets,
    minlength=len(classes)
)

class_weights = 1.0 / class_counts

sample_weights = class_weights[train_targets]

sampler = WeightedRandomSampler(
    weights=torch.DoubleTensor(sample_weights),
    num_samples=len(sample_weights),
    replacement=True
)


# -------------------- DATA LOADERS --------------------

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# -------------------- LOAD RESNET18 MODEL --------------------

model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    patience=2,
    factor=0.5
)


# -------------------- TRAINING --------------------

best_val_accuracy = 0.0
best_model_weights = copy.deepcopy(model.state_dict())
epochs_without_improvement = 0

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_accuracy = 100 * correct / total
    average_loss = running_loss / len(train_loader)


    # -------------------- VALIDATION --------------------

    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_accuracy = 100 * val_correct / val_total

    scheduler.step(val_accuracy)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}], "
        f"Loss: {average_loss:.4f}, "
        f"Training Accuracy: {train_accuracy:.2f}%, "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )


    # -------------------- SAVE BEST MODEL --------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_model_weights = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0

        print("Best model updated!")

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping: no validation improvement.")
        break


# -------------------- FINAL TESTING --------------------

model.load_state_dict(best_model_weights)
model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

all_predictions = np.array(all_predictions)
all_labels = np.array(all_labels)

correct = np.sum(all_predictions == all_labels)
total = len(all_labels)

test_accuracy = 100 * correct / total

print("\nFinal Test Accuracy:", f"{test_accuracy:.2f}%")

print("\nPer-Class Accuracy:")

for class_id, class_name in enumerate(classes):

    mask = all_labels == class_id

    class_correct = np.sum(
        all_predictions[mask] == class_id
    )

    class_total = np.sum(mask)

    accuracy = (
        100 * class_correct / class_total
        if class_total > 0 else 0
    )

    print(
        f"{class_name}: {accuracy:.2f}% "
        f"({class_correct}/{class_total})"
    )


# -------------------- CONFUSION MATRIX --------------------

matrix = np.zeros(
    (len(classes), len(classes)),
    dtype=int
)

for actual, predicted in zip(all_labels, all_predictions):
    matrix[actual, predicted] += 1

print("\nConfusion Matrix:")
print(matrix)
print("Class order:", classes)


# -------------------- SAVE FINAL MODEL --------------------

os.makedirs("models", exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "classes": classes
    },
    MODEL_PATH
)

print("\nModel saved successfully at:", MODEL_PATH)
