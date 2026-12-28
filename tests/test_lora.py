import pytest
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

def test_neutralite_exacte(x, model, cfg):
    # modele DEV seedé, x aleatoire seedé
    y_ref = model(x)  #(AVANT injection — meme instance, pas un clone!)
    ft_model, num_adapters= inject_lora(cfg, model, r=8, alpha=16, cibles=("q_proj", "v_proj"))
    print(num_adapters)
    assert torch.equal(ft_model(x), y_ref)      # torch.equal, pas allclose : la beauthe

def test_grads_aux_seuls(model, cfg, x, y):
    # injection, forward+backward sur une loss quelconque
    ft_model, _= inject_lora(cfg, model, r=8, alpha=16, cibles=("q_proj", "v_proj"))
    _, loss = ft_model(x, y)
    loss.backward()
    for name, p in ft_model.named_parameters():
        if isinstance(model.get_submodule(name), LoRALinear):
            if name.endswith(("q_proj", "v_proj")):
                assert p.grad is not None
            else:
                assert p.grad is None
    # pour tous les params : base -> p.grad is None ; A/B -> p.grad is not None


#def test_compte_exact():
    # trainable = somme des numel de lora_parameters(model)
    # attendu : n_adapters * (r*in + r*out) — chiffre LE exactement, puis assert

#def test_merge():
    # y_avant = model(x) sur le modele injecte (apres avoir abime B : B.normal_())
    # merge_lora(model) ; y_apres = model(x)
    # assert allclose(y_avant, y_apres, atol=1e-6)

#def test_la_base_est_intouchee():
    # checksum des poids de base AVANT entraînement (sum de to(dtype=float64))
    # 50 steps d'optimizer sur lora_parameters uniquement
    # assert checksum APRES == checksum AVANT, et loss fin < loss debut