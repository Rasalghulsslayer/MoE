import pytest
import hashlib
from model.config import ModelConfig, DEV
from utils.runtime import set_seed
import torch
from model.transformer import Transformer
from model.lora import LoRALinear, lora_parameters, merge_lora, inject_lora

@pytest.fixture
def cfg():
    return DEV

B = 2
T = 5

@pytest.fixture
def x(cfg):
    set_seed(0)
    return torch.randint(0, cfg.vocab_size, (B, T))

@pytest.fixture
def y(cfg):
    set_seed(1)
    return torch.randint(0, cfg.vocab_size, (B, T))

@pytest.fixture
def model(cfg):
    set_seed(0)
    return Transformer(cfg)

def test_neutralite_exacte(x, model):
    y_ref = model(x)[0]
    ft_model, _ = inject_lora(model, r=8, alpha=16, cibles=("q_proj", "v_proj"))
    assert torch.equal(ft_model(x)[0], y_ref)      

def test_grads_aux_seuls(model, x, y):
    ft_model, _= inject_lora(model, r=8, alpha=16, cibles=("q_proj", "v_proj"))
    _, loss = ft_model(x, y)
    loss.backward()
    for _, mod in ft_model.named_modules():
        if isinstance(mod, LoRALinear):
            assert mod.A.weight.grad is not None and mod.B.weight.grad is not None and mod.base.weight.grad is None


def test_compte_exact(model, cfg):
    ft_model, num_adapters = inject_lora(model, r=8, alpha=16, cibles=("q_proj", "v_proj"))
    count_params = (num_adapters / 2 * ((cfg.d_model * 8 + 8 * cfg.d_model) + (cfg.d_model * 8 + 8 * cfg.n_kv_heads * cfg.head_dim)))
    num_params = 0
    for _,p in lora_parameters(ft_model):
        num_params += p.numel()
    assert count_params == num_params

def test_merge(model, x):
    ft_model, _ = inject_lora(model, r=8, alpha= 16, cibles=("q_proj", "v_proj"))
    for _, mod in ft_model.named_modules():
        if isinstance(mod, LoRALinear):
            mod.B.weight.data.normal_(std=0.01)
            break 
    y_avant = ft_model(x)[0]
    merged = merge_lora(ft_model) 
    y_apres = merged(x)[0]
    assert torch.allclose(y_avant, y_apres, atol=1e-6)

def checksum(model):
    return sum(p.sum().item() for name, p in model.named_parameters() if not name.endswith(("A.weight", "B.weight")))

def test_la_base_est_intouchee(model, x, y):
    ft_model, _ = inject_lora(model, 8, 16, cibles=("q_proj", "v_proj"))
    checksum_av = checksum(ft_model)
    optimizer = torch.optim.AdamW(lora_parameters(model))
    for i in range(50):
                _, loss = ft_model(x, y)
                if i == 0:
                    loss_debut = loss
                elif i == 49:
                    loss_fin = loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
    checksum_ap = checksum(ft_model)
    assert loss_fin < loss_debut
    assert checksum_av == checksum_ap
