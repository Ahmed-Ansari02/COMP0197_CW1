"""
COMP0197 Coursework 1 - Task 1: The Dynamics of Generalization
Training script: Downloads CIFAR-10, trains baseline and regularized models.

GenAI Usage Statement:
Claude (Anthropic) was used as an assistive tool for this coursework.
It assisted with code structure, implementation of training loops, and
drafting the technical analysis. All code was reviewed, tested, and
verified by the author.
"""

import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


# ============================================================
# Model Definitions
# ============================================================

class BaselineModel(nn.Module):
    """Deep feedforward network (6 Linear layers) without regularization.

    Architecture: 3072 -> 512 -> 256 -> 128 -> 64 -> 32 -> 10
    Uses ReLU activations between layers.

    Args:
        num_classes (int): Number of output classes. Default: 10.
    """

    def __init__(self, num_classes=10):
        """Initialise layers."""
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(3072, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 64)
        self.fc5 = nn.Linear(64, 32)
        self.fc6 = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        """Forward pass through the network.

        Args:
            x (torch.Tensor): Input images, shape (N, 3, 32, 32).

        Returns:
            torch.Tensor: Logits, shape (N, num_classes).
        """
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.relu(self.fc4(x))
        x = self.relu(self.fc5(x))
        x = self.fc6(x)
        return x


class RegularizedModel(nn.Module):
    """Deep feedforward network (6 Linear layers) with BatchNorm and Dropout.

    Architecture: 3072 -> 512 -> 256 -> 128 -> 64 -> 32 -> 10
    Each hidden layer: Linear -> BatchNorm -> ReLU -> Dropout.
    Trained with SGD + weight decay for additional L2 regularization.

    Args:
        num_classes (int): Number of output classes. Default: 10.
        dropout_rate (float): Dropout probability. Default: 0.3.
    """

    def __init__(self, num_classes=10, dropout_rate=0.3):
        """Initialise layers including BatchNorm and Dropout."""
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(3072, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.fc4 = nn.Linear(128, 64)
        self.bn4 = nn.BatchNorm1d(64)
        self.fc5 = nn.Linear(64, 32)
        self.bn5 = nn.BatchNorm1d(32)
        self.fc6 = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        """Forward pass through the network.

        Args:
            x (torch.Tensor): Input images, shape (N, 3, 32, 32).

        Returns:
            torch.Tensor: Logits, shape (N, num_classes).
        """
        x = self.flatten(x)
        x = self.dropout(self.relu(self.bn1(self.fc1(x))))
        x = self.dropout(self.relu(self.bn2(self.fc2(x))))
        x = self.dropout(self.relu(self.bn3(self.fc3(x))))
        x = self.dropout(self.relu(self.bn4(self.fc4(x))))
        x = self.dropout(self.relu(self.bn5(self.fc5(x))))
        x = self.fc6(x)
        return x


# ============================================================
# Training and Evaluation Functions
# ============================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train model for one epoch.

    Args:
        model (nn.Module): The neural network.
        dataloader (DataLoader): Training data loader.
        criterion (nn.Module): Loss function.
        optimizer (optim.Optimizer): Optimizer.
        device (torch.device): Computation device.

    Returns:
        tuple: (avg_loss (float), accuracy (float)) over the epoch.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)

    return total_loss / total, correct / total


def evaluate(model, dataloader, criterion, device):
    """Evaluate model on a dataset.

    Args:
        model (nn.Module): The neural network.
        dataloader (DataLoader): Data loader for evaluation.
        criterion (nn.Module): Loss function.
        device (torch.device): Computation device.

    Returns:
        tuple: (avg_loss (float), accuracy (float)).
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

    return total_loss / total, correct / total


# ============================================================
# Main
# ============================================================

def main():
    """Main training function.

    Downloads CIFAR-10, trains a baseline model (no regularization) and
    a regularized model (BatchNorm + Dropout + weight decay + SGD),
    then saves both models and their training histories.
    """
    print("=" * 60)
    print("COMP0197 - Task 1: The Dynamics of Generalization")
    print("Training Script")
    print("=" * 60)

    # Reproducibility
    torch.manual_seed(42)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    num_epochs = 30
    batch_size = 256

    # Data: CIFAR-10 with standard normalization
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    print("\nDownloading CIFAR-10...")
    train_dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    # Test set loaded but not used in training (used in task.py)
    datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

    # Split training data into train (45k) and validation (5k)
    train_set, val_set = random_split(
        train_dataset, [45000, 5000],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()

    # ===================== Baseline Model =====================
    print("\n" + "=" * 60)
    print("Training BASELINE model (no regularization, Adam optimizer)")
    print("=" * 60)

    baseline = BaselineModel().to(device)
    opt_baseline = optim.Adam(baseline.parameters(), lr=1e-3)

    baseline_hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(num_epochs):
        tr_loss, tr_acc = train_one_epoch(
            baseline, train_loader, criterion, opt_baseline, device
        )
        vl_loss, vl_acc = evaluate(baseline, val_loader, criterion, device)

        baseline_hist["train_loss"].append(tr_loss)
        baseline_hist["train_acc"].append(tr_acc)
        baseline_hist["val_loss"].append(vl_loss)
        baseline_hist["val_acc"].append(vl_acc)

        print(
            f"  Epoch [{epoch+1:2d}/{num_epochs}]  "
            f"Train Loss: {tr_loss:.4f}  Train Acc: {tr_acc:.4f}  "
            f"Val Loss: {vl_loss:.4f}  Val Acc: {vl_acc:.4f}"
        )

    # ================== Regularized Model =====================
    print("\n" + "=" * 60)
    print("Training REGULARIZED model (BN + Dropout + Weight Decay, SGD)")
    print("=" * 60)

    regularized = RegularizedModel(dropout_rate=0.3).to(device)
    opt_reg = optim.SGD(
        regularized.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt_reg, T_max=num_epochs)

    reg_hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(num_epochs):
        tr_loss, tr_acc = train_one_epoch(
            regularized, train_loader, criterion, opt_reg, device
        )
        vl_loss, vl_acc = evaluate(regularized, val_loader, criterion, device)
        scheduler.step()

        reg_hist["train_loss"].append(tr_loss)
        reg_hist["train_acc"].append(tr_acc)
        reg_hist["val_loss"].append(vl_loss)
        reg_hist["val_acc"].append(vl_acc)

        print(
            f"  Epoch [{epoch+1:2d}/{num_epochs}]  "
            f"Train Loss: {tr_loss:.4f}  Train Acc: {tr_acc:.4f}  "
            f"Val Loss: {vl_loss:.4f}  Val Acc: {vl_acc:.4f}"
        )

    # ===================== Save ================================
    save_path = os.path.join(os.path.dirname(__file__), "models.pth")
    torch.save(
        {
            "baseline_state": baseline.state_dict(),
            "regularized_state": regularized.state_dict(),
            "baseline_history": baseline_hist,
            "reg_history": reg_hist,
        },
        save_path,
    )
    print(f"\nModels and histories saved to {save_path}")
    print("Training complete.")


if __name__ == "__main__":
    main()
