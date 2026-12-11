import dataclasses
import torch.nn as nn
from torch.nn import functional as F
from model.transformer import Transformer
from model.config import ModelConfig, DEV
from model.rope import RotaryEmbedding

PIPE_CFG = dataclasses.replace(DEV, tie_embeddings=False) 

class Stage(nn.Module):
    """Pipelining du modèle pour optimiser la mémoire"""

    def __init__(self, cfg: ModelConfig, layers: nn.ModuleList, stage: int, n_stages: int, embed_tokens=None, rope=None, norm=None, lm_head=None):
        super().__init__()
        self.cfg, self.stage, self.n_stages = cfg, stage, n_stages
        self.first, self.last = stage == 0, stage == n_stages -1
        self.layers = layers
        if self.first:
            self.embed_tokens = embed_tokens
            self.rope = rope
        if self.last:
            self.norm = norm
            self.lm_head = lm_head

    @classmethod
    def from_model(cls, model: Transformer, stage: int, n_stages: int) -> "Stage":
        """Découpe model (construit une fois, même graine) en sa tranche stage"""
        assert model.cfg.n_layers % n_stages == 0
        tranche = model.cfg.n_layers // n_stages
        couches = nn.ModuleList(list(model.layers)[stage*tranche:(stage+1)*tranche])
        return cls(model.cfg, couches, stage, n_stages,
                   embed_tokens=model.embed_tokens if stage == 0 else None,
                   rope=model.rope if stage == 0 else None,
                   norm=model.norm if stage == n_stages - 1 else None,
                   lm_head=model.lm_head if stage == n_stages - 1 else None)

    def forward(self, idx=None, activations=None, target=None):
        """"""

        if self.first:
            T = idx.shape[1]
            cos, sin = self.rope(0, T)
        else:
            T = activations.shape[1]
            rope = RotaryEmbedding(self.cfg.head_dim, self.cfg.sliding_window, self.cfg.rope_theta)
            cos, sin = rope(0, T)

        if self.first:
            x = self.embed_tokens(idx)
        else:
            x = activations

        for layer in self.layers:
            x = layer(x, cos, sin)        

        if self.last:
            x = self.norm(x)
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, PIPE_CFG.vocab_size), target.view(-1)) if target is not None else None
            return (logits, loss)
        else:
            return(x)
        

        


