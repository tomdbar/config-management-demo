import warnings
warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")

import torch
from torch import nn

from omegaconf import DictConfig, OmegaConf
from typing import Literal

torch.use_deterministic_algorithms(True)  # Makes operations deterministic when possible

import hydra
from pydantic import BaseModel, Field, ConfigDict

class MLPConfig(BaseModel):
    model_config = ConfigDict(extra="forbid") # Disallow extra fields

    in_dim: int = Field(..., ge=1)
    hidden_dim: int = Field(..., ge=1)
    dropout: float = Field(0.1, ge=0, le=1)
    activation: Literal["relu","gelu"] = "relu"

class MLP(nn.Module):
    def __init__(
        self,
        cfg: MLPConfig
    ):
        super().__init__()
        act = {"relu": nn.ReLU, "gelu": nn.GELU}[cfg.activation]
        self.net = nn.Sequential(
            nn.Linear(cfg.in_dim, cfg.hidden_dim),
            act(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    print(f"---Resolved config---\n{OmegaConf.to_yaml(cfg)}")
    torch.manual_seed(cfg.seed)
    mlp_config = MLPConfig.model_validate(cfg.model)
    print(f"---Validated config---\n{mlp_config}")
    network = MLP(mlp_config)
    x = torch.ones(1, cfg.model.in_dim)
    out = network(x)
    print(f"\n--Successfully ran MLP---\nOutput: {out.item():.3f}")

if __name__ == "__main__":
    main()
    