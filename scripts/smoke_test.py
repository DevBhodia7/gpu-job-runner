"""Train a tiny model for a few steps to prove the GPU setup works before real training."""
import argparse
import sys

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--cpu", action="store_true", help="check the code path without a GPU")
device = "cpu" if parser.parse_args().cpu else "cuda"

if device == "cuda" and not torch.cuda.is_available():
    sys.exit("SMOKE TEST FAILED: PyTorch cannot see a CUDA GPU")

torch.manual_seed(0)
x = torch.randn(512, 16, device=device)
y = x.sum(dim=1, keepdim=True)
model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

losses = []
for _ in range(100):
    loss = torch.nn.functional.mse_loss(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

print("device:", torch.cuda.get_device_name() if device == "cuda" else "cpu")
print(f"loss: {losses[0]:.3f} -> {losses[-1]:.3f}")
if not losses[-1] < losses[0] / 2:
    sys.exit("SMOKE TEST FAILED: the loss did not fall")
print("SMOKE TEST PASSED")
