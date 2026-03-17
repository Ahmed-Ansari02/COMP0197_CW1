"""
COMP0197 Coursework 1 - Task 2: Robust Representation via MixUp and Label Smoothing
Training script: Trains baseline and MixUp+LabelSmoothing models on CIFAR-10.

GenAI Usage Statement:
Claude (Anthropic) was used as an assistive tool for this coursework.
It assisted with code structure, implementation of from-scratch MixUp and
Label Smoothing, and drafting the technical report. All code was reviewed,
tested, and verified by the author.
"""

import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


# ============================================================
# Model Definition
# ============================================================

class ConvNet(nn.Module):
    """Custom CNN built from layer primitives for CIFAR-10 classification.

    Architecture:
        Conv2d(3,32) -> BN -> ReLU ->
        Conv2d(32,64) -> BN -> ReLU -> MaxPool(2) ->
        Conv2d(64,128) -> BN -> ReLU -> MaxPool(2) ->
        Conv2d(128,256) -> BN -> ReLU -> MaxPool(2) ->
        Flatten -> Linear(256*4*4, 256) -> ReLU -> Dropout ->
        Linear(256, 10)

    Args:
        num_classes (int): Number of output classes. Default: 10.
        dropout_rate (float): Dropout probability. Default: 0.3.
    """

    def __init__(self, num_classes=10, dropout_rate=0.3):
        """Initialise convolutional and fully-connected layers."""
        super().__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        # Fully-connected layers
        self.fc1 = nn.Linear(256 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)
        # Other
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout_rate)
        self.flatten = nn.Flatten()

    def forward(self, x):
        """Forward pass.

        Args:
            x (torch.Tensor): Input images, shape (N, 3, 32, 32).

        Returns:
            torch.Tensor: Logits, shape (N, num_classes).
        """
        # 32x32 -> 32x32
        x = self.relu(self.bn1(self.conv1(x)))
        # 32x32 -> 16x16
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        # 16x16 -> 8x8
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        # 8x8 -> 4x4
        x = self.pool(self.relu(self.bn4(self.conv4(x))))
        # Flatten and classify
        x = self.flatten(x)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


# ============================================================
# From-Scratch: MixUp
# ============================================================

def mixup_data(x, y, alpha=0.2):
    """Apply MixUp augmentation using basic tensor operations.

    Blends pairs of images and one-hot label vectors using
    lambda ~ Beta(alpha, alpha).

    Args:
        x (torch.Tensor): Batch of images, shape (N, C, H, W).
        y (torch.Tensor): Class indices, shape (N,).
        alpha (float): Beta distribution parameter. Default: 0.2.

    Returns:
        tuple: (mixed_x, y_a, y_b, lam) where
            mixed_x (torch.Tensor): Blended images, shape (N, C, H, W).
            y_a (torch.Tensor): Original labels, shape (N,).
            y_b (torch.Tensor): Shuffled labels, shape (N,).
            lam (float): Mixing coefficient sampled from Beta(alpha, alpha).
    """
    # Sample mixing coefficient from Beta distribution
    lam = torch.distributions.Beta(
        torch.tensor(alpha), torch.tensor(alpha)
    ).sample().item()

    batch_size = x.size(0)
    # Random permutation for pairing
    index = torch.randperm(batch_size)

    # Linear interpolation of inputs (basic tensor operations)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    y_a = y
    y_b = y[index]

    return mixed_x, y_a, y_b, lam


# ============================================================
# From-Scratch: Label Smoothing Cross-Entropy
# ============================================================

def label_smoothing_cross_entropy(logits, targets, num_classes=10,
                                  smoothing=0.1):
    """Cross-entropy loss with label smoothing, implemented from scratch.

    Converts hard one-hot targets to soft targets:
        t_smooth = (1 - eps) * one_hot(target) + eps / K
    Then computes: loss = -sum(t_smooth * log_softmax(logits)) / N

    Uses numerically stable log-softmax computed from basic tensor ops.

    Args:
        logits (torch.Tensor): Raw predictions, shape (N, K).
        targets (torch.Tensor): Class indices, shape (N,).
        num_classes (int): Number of classes K. Default: 10.
        smoothing (float): Smoothing parameter epsilon in [0, 1). Default: 0.1.

    Returns:
        torch.Tensor: Scalar loss value.
    """
    # Numerically stable log-softmax (basic tensor operations)
    max_vals = logits.max(dim=1, keepdim=True)[0]
    shifted = logits - max_vals
    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=1, keepdim=True))
    log_probs = shifted - log_sum_exp  # shape (N, K)

    # Build soft targets from hard labels
    # one_hot: shape (N, K), 1.0 at target index, 0.0 elsewhere
    one_hot = torch.zeros_like(logits)
    one_hot.scatter_(1, targets.unsqueeze(1), 1.0)

    confidence = 1.0 - smoothing
    smooth_val = smoothing / num_classes
    soft_targets = one_hot * confidence + smooth_val  # shape (N, K)

    # Cross-entropy: -sum(soft_targets * log_probs) averaged over batch
    loss = -(soft_targets * log_probs).sum(dim=1).mean()

    return loss


# ============================================================
# Training and Evaluation
# ============================================================

def train_one_epoch_standard(model, dataloader, criterion, optimizer, device):
    """Train one epoch with standard cross-entropy (baseline).

    Args:
        model (nn.Module): Network.
        dataloader (DataLoader): Training data.
        criterion (nn.Module): Loss function (nn.CrossEntropyLoss).
        optimizer (optim.Optimizer): Optimizer.
        device (torch.device): Device.

    Returns:
        tuple: (avg_loss (float), accuracy (float)).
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


def train_one_epoch_mixup(model, dataloader, optimizer, device,
                          alpha=0.2, smoothing=0.1, num_classes=10):
    """Train one epoch with MixUp augmentation and Label Smoothing loss.

    Args:
        model (nn.Module): Network.
        dataloader (DataLoader): Training data.
        optimizer (optim.Optimizer): Optimizer.
        device (torch.device): Device.
        alpha (float): MixUp Beta parameter. Default: 0.2.
        smoothing (float): Label smoothing epsilon. Default: 0.1.
        num_classes (int): Number of classes. Default: 10.

    Returns:
        tuple: (avg_loss (float), accuracy (float)).
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)

        # Apply MixUp
        mixed_inputs, y_a, y_b, lam = mixup_data(inputs, targets, alpha)

        optimizer.zero_grad()
        outputs = model(mixed_inputs)

        # Combined label-smoothing loss for mixed targets
        loss = (lam * label_smoothing_cross_entropy(
                    outputs, y_a, num_classes, smoothing)
                + (1.0 - lam) * label_smoothing_cross_entropy(
                    outputs, y_b, num_classes, smoothing))
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        # Accuracy on the dominant label (approximate for MixUp)
        _, predicted = outputs.max(1)
        correct += (lam * predicted.eq(y_a).sum().item()
                    + (1.0 - lam) * predicted.eq(y_b).sum().item())
        total += targets.size(0)

    return total_loss / total, correct / total


def evaluate(model, dataloader, criterion, device):
    """Evaluate model on a dataset.

    Args:
        model (nn.Module): Network.
        dataloader (DataLoader): Evaluation data.
        criterion: Loss function (callable).
        device (torch.device): Device.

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

    Downloads CIFAR-10, trains a baseline CNN and a CNN with MixUp + Label
    Smoothing (both with manual early stopping), and saves all artefacts.
    """
    print("=" * 60)
    print("COMP0197 - Task 2: Robust Representation via MixUp & Label Smoothing")
    print("Training Script")
    print("=" * 60)

    torch.manual_seed(42)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    max_epochs = 50
    batch_size = 128
    patience = 10
    mixup_alpha = 0.2
    label_smooth_eps = 0.1
    lr = 1e-3

    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    print("\nDownloading CIFAR-10...")
    train_dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

    train_set, val_set = random_split(
        train_dataset, [45000, 5000],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss()

    # =================== Baseline CNN ========================
    print("\n" + "=" * 60)
    print("Training BASELINE CNN (standard cross-entropy, no MixUp)")
    print("=" * 60)

    baseline = ConvNet(dropout_rate=0.3).to(device)
    opt_base = optim.Adam(baseline.parameters(), lr=lr)

    base_hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_ctr = 0
    best_base_state = None

    for epoch in range(max_epochs):
        tr_loss, tr_acc = train_one_epoch_standard(
            baseline, train_loader, criterion, opt_base, device
        )
        vl_loss, vl_acc = evaluate(baseline, val_loader, criterion, device)

        base_hist["train_loss"].append(tr_loss)
        base_hist["train_acc"].append(tr_acc)
        base_hist["val_loss"].append(vl_loss)
        base_hist["val_acc"].append(vl_acc)

        print(
            f"  Epoch [{epoch+1:2d}/{max_epochs}]  "
            f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f}  "
            f"Val Loss: {vl_loss:.4f}  Acc: {vl_acc:.4f}"
        )

        # Manual early stopping
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            patience_ctr = 0
            best_base_state = copy.deepcopy(baseline.state_dict())
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"  -> Early stopping at epoch {epoch+1}")
                break

    baseline.load_state_dict(best_base_state)

    # ============= MixUp + Label Smoothing CNN ===============
    print("\n" + "=" * 60)
    print(f"Training MixUp+LabelSmoothing CNN (alpha={mixup_alpha}, "
          f"eps={label_smooth_eps})")
    print("=" * 60)

    torch.manual_seed(42)
    mixup_model = ConvNet(dropout_rate=0.3).to(device)
    opt_mix = optim.Adam(mixup_model.parameters(), lr=lr)

    mix_hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_ctr = 0
    best_mix_state = None

    for epoch in range(max_epochs):
        tr_loss, tr_acc = train_one_epoch_mixup(
            mixup_model, train_loader, opt_mix, device,
            alpha=mixup_alpha, smoothing=label_smooth_eps,
        )
        vl_loss, vl_acc = evaluate(
            mixup_model, val_loader, criterion, device
        )

        mix_hist["train_loss"].append(tr_loss)
        mix_hist["train_acc"].append(tr_acc)
        mix_hist["val_loss"].append(vl_loss)
        mix_hist["val_acc"].append(vl_acc)

        print(
            f"  Epoch [{epoch+1:2d}/{max_epochs}]  "
            f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f}  "
            f"Val Loss: {vl_loss:.4f}  Acc: {vl_acc:.4f}"
        )

        # Manual early stopping
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            patience_ctr = 0
            best_mix_state = copy.deepcopy(mixup_model.state_dict())
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"  -> Early stopping at epoch {epoch+1}")
                break

    mixup_model.load_state_dict(best_mix_state)

    # ======================== Save ============================
    save_path = os.path.join(os.path.dirname(__file__), "models.pth")
    torch.save(
        {
            "baseline_state": baseline.state_dict(),
            "mixup_state": mixup_model.state_dict(),
            "baseline_history": base_hist,
            "mixup_history": mix_hist,
            "mixup_alpha": mixup_alpha,
            "label_smooth_eps": label_smooth_eps,
        },
        save_path,
    )
    print(f"\nModels and histories saved to {save_path}")
    print("Training complete.")


if __name__ == "__main__":
    main()
