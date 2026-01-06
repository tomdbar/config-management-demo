import warnings
warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")

import torch
from torch import nn
from omegaconf import DictConfig, OmegaConf

torch.use_deterministic_algorithms(True)  # Makes operations deterministic when possible

import hydra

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

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    print(f"---Resolved config---\n{OmegaConf.to_yaml(cfg)}")
    torch.manual_seed(cfg.seed)
    network = MLP(**cfg.model)
    x = torch.ones(1, cfg.model.in_dim)
    out = network(x)
    print(f"--Successfully ran MLP---\nOutput: {out.item():.3f}")

if __name__ == "__main__":
    main()