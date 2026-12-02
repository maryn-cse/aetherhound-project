
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # save the graph, no window
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

FEATURES = Path("data/ml/features.npz")
MODEL_FILE = Path("data/ml/autoencoder.pt")
LOSS_PLOT = Path("data/ml/training_loss.png")

EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
LATENT_SIZE = 12          # the compressed code is much smaller than the input
THRESHOLD_MARGIN = 1.2    # threshold = 1.2 x highest normal error

torch.manual_seed(0)
np.random.seed(0)


class AutoEncoder(nn.Module):
    def __init__(self, n_inputs, latent=LATENT_SIZE):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_inputs, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, n_inputs),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def reconstruction_error(model, x):
    """Mean squared error for every sample (one value per spectrogram column)."""
    model.eval()
    with torch.no_grad():
        t = torch.from_numpy(np.asarray(x, dtype=np.float32))
        return ((model(t) - t) ** 2).mean(dim=1).numpy()


def main():
    if not FEATURES.exists():
        raise SystemExit("Run  python src/ml_data.py  first")
    data = np.load(FEATURES)
    x_normal = data["x_normal"].astype(np.float32)
    n_inputs = x_normal.shape[1]

    # 80 % training, 20 % validation (both are NORMAL audio)
    order = np.random.permutation(len(x_normal))
    split = int(0.8 * len(order))
    x_train = torch.from_numpy(x_normal[order[:split]])
    x_val = torch.from_numpy(x_normal[order[split:]])

    model = AutoEncoder(n_inputs)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    print("AETHERHOUND - AUTOENCODER TRAINING")
    print("----------------------------------")
    print(f"Inputs: {n_inputs}  |  compressed code: {LATENT_SIZE}")
    print(f"Training samples: {len(x_train)}  |  validation samples: {len(x_val)}")

    train_losses, val_losses = [], []
    best_val, best_state = float("inf"), None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(x_train))
        total = 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            batch = x_train[perm[i:i + BATCH_SIZE]]
            optimiser.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        train_loss = total / len(x_train)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), x_val).item()
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{EPOCHS}  train loss {train_loss:.4f}  val loss {val_loss:.4f}")

    model.load_state_dict(best_state)

    # threshold from NORMAL data only
    normal_errors = reconstruction_error(model, x_normal)
    threshold = float(normal_errors.max() * THRESHOLD_MARGIN)
    print("----------------------------------")
    print(f"Normal error: mean {normal_errors.mean():.4f}, highest {normal_errors.max():.4f}")
    print(f"Detection threshold: {threshold:.4f}")

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "n_inputs": n_inputs,
                "latent": LATENT_SIZE, "threshold": threshold}, MODEL_FILE)
    print(f"Saved model: {MODEL_FILE}")

    # loss graph
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Training loss")
    plt.plot(val_losses, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("Autoencoder training on normal audio")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT, dpi=150)
    print(f"Saved graph: {LOSS_PLOT}")

    # quick look at the test files (full evaluation comes in the next step)
    print("----------------------------------")
    print("Test files (share of columns above the threshold):")
    for key in sorted(k for k in data.files if k.startswith("test_")):
        errors = reconstruction_error(model, data[key])
        share = 100.0 * float((errors > threshold).mean())
        print(f"  {key[5:]:<14} mean error {errors.mean():8.4f}   above threshold {share:5.1f} %")


if __name__ == "__main__":
    main()