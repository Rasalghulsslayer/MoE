import torch 
import torch.nn as nn
from model.config import ModelConfig
from model.layers import FeedForward
from model.transformer import Transformer, TransformerBlock

class LoRALinear(nn.Module):
    """Fine-tunning method."""

    def __init__(self, cfg: ModelConfig, layer: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = layer
        self.A = nn.Linear(cfg.d_model, r, bias=False)
        self.B = nn.Linear(r, cfg.d_model, bias=False)
        self.r = r
        self.alpha = alpha

        nn.init.zeros_(self.B.weight)

        self.base.weight.requires_grad_(False)
        self.A.weight.requires_grad_(True)
        self.B.weight.requires_grad_(True)    

    @property 
    def scale(self):
        return self.alpha / self.r

    def forward(self, x):
        return (self.base(x) + self.B(self.A(x)) * self.scale)


def inject_lora(cfg: ModelConfig, model: Transformer, r: int, alpha: float, cibles: tuple):
    adaptaters_count = 0
    modules_list = [(name, mod) for name, mod in model.named_modules() if name.endswith(cibles)]
    for name, mod in modules_list:
        parent_name, _, attr = name.rpartition('.')
        parent = model.get_submodule(parent_name)
        setattr(parent, attr, LoRALinear(cfg, mod, r, alpha))
        adaptaters_count += 1
    return (model, adaptaters_count)


def lora_parameters(model: Transformer):
    return [(name, p) for name, p in model.named_parameters() if isinstance(model.get_submodule(name), LoRALinear)]


def merge_lora(model: ModelConfig):
    with torch.no_grad():
        modules_list = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, LoRALinear)]
        for name, mod in modules_list:
            mod.base.weight += mod.scale * (mod.B.weight @ mod.A.weight)
            mod.B.weight.zero_()
            parent_name, _, attr = name.rpartition('.')
            parent = model.get_submodule(parent_name)
            setattr(parent, attr, mod.base)
    return model