import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from model.lora import inject_lora, lora_parameters

NOM = "croissantllm/CroissantLLMBase"
CIBLE = (1_572_864, "48 adapters x 2 x 2048x8")   # le compte attendu, et POURQUOI


@pytest.fixture(scope="module")
def modele():
    """Charge UNE fois pour tout le fichier (le chargement 4-bit coute ~10 s)."""
    tok = AutoTokenizer.from_pretrained(NOM)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(NOM, quantization_config=bnb, device_map="mps")

    # LE GESTE A TESTER : gele la base entiere, PUIS injecte.
    # (L'ordre est une question que tu t'es deja posee : inject_lora re-active A/B.)
    for p in model.parameters():
        p.requires_grad_(False)
    model_ft, n_adapters = inject_lora(model, 8, 16, cibles=("q_proj", "v_proj"))
    return model_ft, tok, n_adapters


def test_compte_entrainable(modele):
    model_ft, _, n_adapters = modele
    assert n_adapters == 48

    lora_count = sum(p.numel() for _, p in lora_parameters(model_ft))
    attendu, pourquoi = CIBLE
    assert lora_count == attendu, f"{lora_count} != {attendu} ({pourquoi})"

    # Personne d'autre que les adapters ne doit apprendre :
    vivants = sum(p.numel() for p in model_ft.parameters() if p.requires_grad)
    assert vivants == attendu, f"parametres vivants hors adapters : {vivants - attendu}"


def test_grads_aux_seuls_hf(modele):
    model_ft, tok, _ = modele
    ids = tok("La tour Eiffel se trouve", return_tensors="pt").to("mps")
    out = model_ft(input_ids=ids.input_ids, labels=ids.input_ids)   # le CausalLM decale tout seul
    out.loss.backward()

    for nom, p in model_ft.named_parameters():
        if nom.endswith(("A.weight", "B.weight")):
            assert p.grad is not None, f"l'adapter {nom} n'a pas recu de gradient"
        else:
            assert p.grad is None, f"la base a recu un gradient : {nom}"


def test_un_pas_ne_casse_rien(modele):
    model_ft, tok, _ = modele
    ids = tok("La tour Eiffel se trouve", return_tensors="pt").to("mps")

    out1 = model_ft(input_ids=ids.input_ids, labels=ids.input_ids)

    opt = torch.optim.AdamW([p for _, p in lora_parameters(model_ft)], lr=1e-3)
    opt.zero_grad(); out1.loss.backward(); opt.step()

    with torch.no_grad():
        out2 = model_ft(input_ids=ids.input_ids, labels=ids.input_ids)

    print("loss avant :", out1.loss.item(), "| apres :", out2.loss.item())
    assert out2.loss < out1.loss, "un pas n'a pas baisse la loss de son propre batch"