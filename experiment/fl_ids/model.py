"""Small 1-D CNN for flow-feature intrusion detection (< 50k parameters)."""
import torch
import torch.nn as nn


class CNN1D(nn.Module):
    def __init__(self, n_features: int, n_classes: int):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv1d(16, 32, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.fc1 = nn.Linear(32 * 8, 64)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x).flatten(1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def get_vec(model: nn.Module):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).cpu().numpy().astype("float32")


def set_vec(model: nn.Module, vec) -> None:
    v = torch.as_tensor(vec, dtype=torch.float32)
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(v[i:i + n].view_as(p))
        i += n
