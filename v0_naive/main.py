import warnings
warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")

import torch
from torch import nn

torch.use_deterministic_algorithms(True)  # Makes operations deterministic when possible

class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        dropout: float,
        activation: str
    ):
        super().__init__()
        act = {"relu": nn.ReLU, "gelu": nn.GELU}[activation]
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            act(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


def main():
    in_dim = 128
    hidden_dim = 256
    dropout = 0.10
    activation = "relu"
    torch.manual_seed(42)
    network = MLP(in_dim, hidden_dim, dropout, activation)
    x = torch.ones(1, in_dim)
    out = network(x)
    print(f"--Successfully ran MLP---\nOutput: {out.item():.3f}")

if __name__ == "__main__":
    main()