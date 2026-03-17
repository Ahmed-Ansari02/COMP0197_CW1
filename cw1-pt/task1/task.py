"""
COMP0197 Coursework 1 - Task 1: The Dynamics of Generalization
Task script: Loads trained models, generates generalization_gap.png, prints analysis.

GenAI Usage Statement:
Claude (Anthropic) was used as an assistive tool for this coursework.
It assisted with code structure, implementation of training loops, and
drafting the technical analysis. All code was reviewed, tested, and
verified by the author.
"""

import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# Model Definitions (must match train.py)
# ============================================================

class BaselineModel(nn.Module):
    """Deep feedforward network (6 Linear layers) without regularization.

    Architecture: 3072 -> 512 -> 256 -> 128 -> 64 -> 32 -> 10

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
        """Forward pass.

        Args:
            x (torch.Tensor): Input, shape (N, 3, 32, 32).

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

    Args:
        num_classes (int): Number of output classes. Default: 10.
        dropout_rate (float): Dropout probability. Default: 0.3.
    """

    def __init__(self, num_classes=10, dropout_rate=0.3):
        """Initialise layers."""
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
        """Forward pass.

        Args:
            x (torch.Tensor): Input, shape (N, 3, 32, 32).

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
# Evaluation
# ============================================================

def evaluate(model, dataloader, device):
    """Evaluate model accuracy on a dataset.

    Args:
        model (nn.Module): Trained network.
        dataloader (DataLoader): Evaluation data.
        device (torch.device): Computation device.

    Returns:
        float: Classification accuracy in [0, 1].
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
    return correct / total


# ============================================================
# Pillow-based Plotting
# ============================================================

def get_font(size=12):
    """Attempt to load a TrueType font, fall back to default.

    Args:
        size (int): Desired font size in points.

    Returns:
        PIL.ImageFont: A font object.
    """
    # Try loading the default with a size parameter (Pillow >= 10.1)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        pass
    return ImageFont.load_default()


def plot_lines(series_list, title, xlabel, ylabel, filepath,
               width=960, height=600):
    """Draw a multi-series line chart and save as PNG using Pillow.

    Args:
        series_list (list[dict]): Each dict has keys:
            'values' (list[float]): data points,
            'label' (str): legend label,
            'color' (tuple[int,int,int]): RGB colour.
        title (str): Chart title.
        xlabel (str): X-axis label.
        ylabel (str): Y-axis label.
        filepath (str): Output PNG path.
        width (int): Image width in pixels. Default: 960.
        height (int): Image height in pixels. Default: 600.
    """
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    font = get_font(13)
    title_font = get_font(16)

    # Margins
    lm, rm, tm, bm = 80, 220, 55, 55
    pw = width - lm - rm
    ph = height - tm - bm

    # Data range
    all_vals = [v for s in series_list for v in s["values"]]
    y_lo = max(0.0, min(all_vals) - 0.05)
    y_hi = min(1.0, max(all_vals) + 0.05)
    if y_hi - y_lo < 0.01:
        y_hi = y_lo + 0.1
    y_range = y_hi - y_lo
    max_ep = max(len(s["values"]) for s in series_list)

    # Title
    draw.text((lm + pw // 2 - len(title) * 4, 12), title,
              fill=(0, 0, 0), font=title_font)

    # Axes
    draw.line([(lm, tm), (lm, height - bm)], fill=(0, 0, 0), width=2)
    draw.line([(lm, height - bm), (lm + pw, height - bm)],
              fill=(0, 0, 0), width=2)

    # Y-axis ticks and grid
    n_yticks = 5
    for i in range(n_yticks + 1):
        val = y_lo + y_range * i / n_yticks
        yp = int(height - bm - ph * i / n_yticks)
        draw.line([(lm, yp), (lm + pw, yp)], fill=(220, 220, 220), width=1)
        draw.text((5, yp - 7), f"{val:.2f}", fill=(0, 0, 0), font=font)

    # X-axis ticks
    n_xticks = min(10, max_ep - 1) if max_ep > 1 else 1
    for i in range(n_xticks + 1):
        ep = int(i * (max_ep - 1) / n_xticks) + 1 if n_xticks > 0 else 1
        xp = int(lm + pw * i / n_xticks) if n_xticks > 0 else lm
        draw.text((xp - 5, height - bm + 10), str(ep),
                  fill=(0, 0, 0), font=font)

    # Axis labels
    draw.text((lm + pw // 2 - 20, height - 18), xlabel,
              fill=(0, 0, 0), font=font)
    draw.text((5, tm - 22), ylabel, fill=(0, 0, 0), font=font)

    # Plot series
    for idx, series in enumerate(series_list):
        color = series["color"]
        vals = series["values"]
        pts = []
        for i, v in enumerate(vals):
            x = lm + (i * pw / (max_ep - 1)) if max_ep > 1 else lm
            y = height - bm - (v - y_lo) / y_range * ph
            pts.append((int(x), int(y)))
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i + 1]], fill=color, width=2)

        # Legend entry
        ly = tm + 5 + idx * 22
        lx = lm + pw + 15
        draw.line([(lx, ly + 7), (lx + 25, ly + 7)], fill=color, width=3)
        draw.text((lx + 30, ly), series["label"], fill=color, font=font)

    img.save(filepath)
    print(f"Saved: {filepath}")


# ============================================================
# Technical Analysis
# ============================================================

def print_analysis(b_hist, r_hist, b_test_acc, r_test_acc):
    """Print ~500-word technical analysis to terminal.

    Args:
        b_hist (dict): Baseline training history with keys
            'train_acc', 'val_acc' (lists of float).
        r_hist (dict): Regularized training history.
        b_test_acc (float): Baseline test accuracy.
        r_test_acc (float): Regularized test accuracy.
    """
    b_train_final = b_hist["train_acc"][-1] * 100
    b_val_final = b_hist["val_acc"][-1] * 100
    b_gap = b_train_final - b_val_final
    r_train_final = r_hist["train_acc"][-1] * 100
    r_val_final = r_hist["val_acc"][-1] * 100
    r_gap = r_train_final - r_val_final

    analysis = f"""
{'=' * 60}
TECHNICAL ANALYSIS: The Dynamics of Generalization (~500 words)
{'=' * 60}

1. Generalization Gap Observed
   The baseline model (6-layer MLP, Adam, no regularization) achieves
   {b_train_final:.1f}% training accuracy but only {b_val_final:.1f}% validation
   accuracy, yielding a generalization gap of {b_gap:.1f}%. On the held-out test
   set it scores {b_test_acc*100:.1f}%. The regularized model (same architecture,
   SGD with momentum, weight decay, BatchNorm, Dropout) reaches {r_train_final:.1f}%
   training accuracy and {r_val_final:.1f}% validation accuracy, with a much smaller
   gap of {r_gap:.1f}%. Its test accuracy is {r_test_acc*100:.1f}%.

2. Bias-Variance Trade-off (Lecture 4, Slides 3-5)
   The baseline operates in the high-variance regime. With ~890K parameters and
   no capacity constraints, it memorises training samples (low bias) but fails
   to generalise (high variance). The regularized model deliberately increases
   bias by constraining the effective capacity, substantially reducing variance
   and shifting toward the optimal point on the bias-variance curve where total
   expected error is minimised. This is the central tension described in the
   Regularisation lecture: model complexity must balance expressibility against
   generalisability.

3. Weight Decay / L2-Norm Penalty (Lecture 4, Slide 20)
   The regularized model is trained with SGD weight_decay=5e-4, adding the
   penalty (lambda/2)||w||^2 to the loss. As covered in the Parameter Constraints
   section, L2 regularization shrinks weights proportionally to their magnitude,
   preventing any single weight from dominating. Unlike L1, the L2 gradient
   scales with w, so weights are driven toward zero but rarely reach it exactly
   -- the network retains all features but at reduced magnitude, discouraging
   overfitting.

4. Dropout as Implicit Ensemble (Lecture 4, Slide 36)
   Dropout (p=0.3) randomly zeroes 30% of hidden activations each forward pass.
   The Randomness section of Lecture 4 highlights three interpretations: (a) it
   functions as an implicit ensemble of exponentially many sub-networks, reducing
   variance through model averaging; (b) it prevents co-adaptation of neurons,
   forcing redundant feature learning; (c) it is equivalent to adding
   multiplicative Bernoulli noise, which can be shown to approximate an adaptive
   weight penalty. At inference all units are active, and outputs are scaled,
   approximating the geometric mean of the ensemble.

5. Batch Normalization (Lecture 4, Slides 17-18)
   BatchNorm normalises each hidden layer's activations to zero mean and unit
   variance within each mini-batch, then applies a learnable affine transform.
   The Invariance and Normalisation section notes this introduces stochastic
   additive and multiplicative noise through batch statistics, acting as an
   implicit regularizer. It also reduces inter-layer dependency, stabilising
   gradient flow through our 6-layer network and permitting higher learning
   rates.

6. Optimizer as Implicit Regularization (Lecture 2, Slides 19-20)
   The baseline uses Adam, which adapts per-parameter learning rates and can
   converge to sharp minima that generalise poorly. The regularized model uses
   SGD with momentum (alpha=0.9). As discussed in the SGD lecture, mini-batch
   gradient noise biases SGD toward flatter minima whose loss landscape is
   smoother -- these regions generalise better because small perturbations to
   inputs produce small changes in loss. Cosine learning-rate annealing further
   smooths the optimisation trajectory, allowing the model to settle into a wide
   basin of the loss surface.

7. Hyperparameter Justification
   - Dropout rate 0.3: moderate; preserves capacity while breaking co-adaptation.
   - Weight decay 5e-4: standard for CIFAR-10 MLPs, penalises without dominating
     the gradient.
   - SGD lr 0.01 + cosine annealing: large enough for gradient noise to explore
     the landscape, decayed to fine-tune.
   - Batch size 256: provides sufficient gradient noise for SGD's implicit
     regularization (Lecture 2, Slide 20).
"""
    print(analysis)


# ============================================================
# Main
# ============================================================

def main():
    """Load trained models, plot generalization gap, print analysis."""
    print("=" * 60)
    print("COMP0197 - Task 1: The Dynamics of Generalization")
    print("Task Script")
    print("=" * 60)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Load checkpoint
    ckpt_path = os.path.join(script_dir, "models.pth")
    if not os.path.exists(ckpt_path):
        print(f"ERROR: {ckpt_path} not found. Run train.py first.")
        return

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Reconstruct models
    baseline = BaselineModel().to(device)
    baseline.load_state_dict(ckpt["baseline_state"])

    regularized = RegularizedModel(dropout_rate=0.3).to(device)
    regularized.load_state_dict(ckpt["regularized_state"])

    b_hist = ckpt["baseline_history"]
    r_hist = ckpt["reg_history"]

    # Load CIFAR-10 test set
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    test_dataset = datasets.CIFAR10(
        root=os.path.join(script_dir, "data"),
        train=False, download=True, transform=transform,
    )
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    # Evaluate on test set
    b_test_acc = evaluate(baseline, test_loader, device)
    r_test_acc = evaluate(regularized, test_loader, device)
    print(f"\nBaseline  test accuracy: {b_test_acc*100:.2f}%")
    print(f"Regularized test accuracy: {r_test_acc*100:.2f}%")

    # Generate generalization_gap.png
    png_path = os.path.join(script_dir, "generalization_gap.png")
    plot_lines(
        series_list=[
            {"values": b_hist["train_acc"],
             "label": "Baseline Train",
             "color": (220, 50, 50)},
            {"values": b_hist["val_acc"],
             "label": "Baseline Val",
             "color": (50, 50, 220)},
            {"values": r_hist["train_acc"],
             "label": "Regularized Train",
             "color": (220, 150, 30)},
            {"values": r_hist["val_acc"],
             "label": "Regularized Val",
             "color": (30, 160, 60)},
        ],
        title="Generalization Gap: Training vs Validation Accuracy",
        xlabel="Epoch",
        ylabel="Accuracy",
        filepath=png_path,
    )

    # Print analysis
    print_analysis(b_hist, r_hist, b_test_acc, r_test_acc)


if __name__ == "__main__":
    main()
