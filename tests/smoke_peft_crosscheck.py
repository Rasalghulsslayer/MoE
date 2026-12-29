import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from model.lora import inject_lora, lora_parameters

NOM = "croissantllm/CroissantLLMBase"


def charge():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    return AutoModelForCausalLM.from_pretrained(
        NOM, quantization_config=bnb, device_map="mps"
    )


if __name__ == "__main__":
    # ---- cote 1 : la reference industrielle ----
    model = charge()
    cfg_peft = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        # perimetre strict : aucun extra (pas d'embedding, pas de modules_to_save)
    )
    model_peft = get_peft_model(model, cfg_peft)
    model_peft.print_trainable_parameters()
    compte_peft = sum(p.numel() for p in model_peft.parameters() if p.requires_grad)
    
    del model, model_peft
    torch.mps.empty_cache()

    # ---- cote 2 : ton implementation ----
    model = charge()
    for p in model.parameters():
        p.requires_grad_(False)
    model, n = inject_lora(model, 8, 16, cibles=("q_proj", "v_proj"))
    compte_toi = sum(p.numel() for _, p in lora_parameters(model))

    # ---- verdict ----
    print(f"peft       : {compte_peft:,}")
    print(f"lora.py: {compte_toi:,}  (adapters: {n})")
    print("VERDICT :", "IDENTIQUES" if compte_peft == compte_toi else "DIFFERENTS")
    assert compte_peft == compte_toi, "les deux implementations ne comptent pas pareil"