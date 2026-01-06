import warnings
warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")

import torch
from torch import nn

from omegaconf import DictConfig, OmegaConf
from typing import Literal

torch.use_deterministic_algorithms(True)  # Makes operations deterministic when possible

import hydra
from pydantic import BaseModel, Field, ConfigDict
from typing import Annotated, Union

class MLPConfig(BaseModel):
    model_config = ConfigDict(extra="forbid") # Disallow extra fields
    
    key: Literal["mlp"] = "mlp"

    in_dim: int = Field(..., ge=1)
    hidden_dim: int = Field(..., ge=1)
    dropout: float = Field(0.1, ge=0, le=1)
    activation: Literal["relu","gelu"] = "relu"

    def build(self):
        return MLP(self)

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

class LinearConfig(BaseModel):
    model_config = ConfigDict(extra="forbid") # Disallow extra fields
    
    key: Literal["linear"] = "linear"
    
    in_dim: int = Field(..., ge=1)
    out_dim: int = Field(..., ge=1)
    bias: bool = Field(default=True)

    def build(self):
        return Linear(self)

class Linear(nn.Module):
    def __init__(
        self,
        cfg: LinearConfig
    ):
        super().__init__()
        self.linear = nn.Linear(cfg.in_dim, cfg.out_dim, cfg.bias)

    def forward(self, x):
        return self.linear(x)

ModelConfig = Annotated[
  Union[MLPConfig, LinearConfig],
  Field(discriminator="key")
]

class ExperimentConfig(BaseModel):
    model: ModelConfig
    seed: int = Field(..., ge=0)

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    print(f"---Resolved config---\n{OmegaConf.to_yaml(cfg)}")
    cfg = ExperimentConfig.model_validate(cfg)
    print(f"---Validated config---\n{cfg}")
    torch.manual_seed(cfg.seed)
    x = torch.ones(1, cfg.model.in_dim)
    network = cfg.model.build()
    out = network(x)
    print(f"\n--Successfully ran---\nOutput: {out.item():.3f}")

if __name__ == "__main__":
    main()
    