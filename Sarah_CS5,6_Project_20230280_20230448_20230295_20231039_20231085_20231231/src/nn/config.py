from dataclasses import dataclass
from typing import Optional

@dataclass
class Config:
    learning_rate: float = 0.01
    epochs: int = 100
    batch_size: int = 32
    loss: str = "mse"            # "mse" or "bce"
    shuffle: bool = True
    seed: Optional[int] = None 