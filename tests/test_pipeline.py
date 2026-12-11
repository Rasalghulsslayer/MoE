import pytest
import torch
import numpy as np
from utils.runtime import set_seed
from training.pipeline import Stage, PIPE_CFG
from model.transformer import Transformer
from training.dataset import make_sequences, get_batch

B, T = 4, 10

@pytest.fixture
def model():
    set_seed(42)
    return Transformer(PIPE_CFG)

@pytest.fixture
def stage_0(model):
    return Stage.from_model(model, 0, 2)

@pytest.fixture
def stage_1(model):
    return Stage.from_model(model, 1, 2)

@pytest.fixture
def x_and_y():
    return torch.randint(0, PIPE_CFG.vocab_size, (B,T)), torch.randint(0, PIPE_CFG.vocab_size, (B,T))

def test_pipeline_consistancy(model, stage_0, stage_1, x_and_y):
    x, y = x_and_y
    assert torch.allclose(model(x, y)[0], stage_1(activations=stage_0(idx = x), target=y)[0], atol=1e-6)
    assert torch.allclose(model(x, y)[1], stage_1(activations=stage_0(idx = x), target=y)[1], atol=1e-6)


