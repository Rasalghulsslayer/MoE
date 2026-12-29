import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from model.lora import inject_lora

if __name__ == "__main__":

    nom = "croissantllm/CroissantLLMBase"
    tok = AutoTokenizer.from_pretrained(nom)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(nom, quantization_config=bnb, device_map="mps")

    #Checking if names compatible with our injection script
    for n, m in model.named_modules():
        if n.endswith("q_proj"):
            print(n, "|", type(m).__name__, "|", m.in_features, "->", m.out_features)
            break

    for n, m in model.named_modules():   
        if n.endswith("v_proj"):
            print(n, "|", type(m).__name__, "|", m.in_features, "->", m.out_features)
            break

    #Counting number of adaptaters 
    num_adapters = 0
    for n, m in model.named_modules():
        if n.endswith(("q_proj", "v_proj")):
            num_adapters += 1
    print(num_adapters)

    #Testing if quantization alterates output
    ids = tok("La tour Eiffel se trouve", return_tensors="pt").to("mps")
    with torch.no_grad():
        l1 = model(**ids).logits
        l2 = model(**ids).logits
    print("instrument :", torch.equal(l1, l2))


    #Testing OUR adapter
    with torch.no_grad():
        y_ref = model(**ids).logits

    model_ft, n_adapters = inject_lora(model, 8, 16, cibles=("q_proj", "v_proj"))
    print("adapters :", n_adapters)          

    with torch.no_grad():
        y_lora = model_ft(**ids).logits
        
    print("neutralité :", torch.equal(y_lora, y_ref))

    #Skip gradient calculations for frozen model
    for p in model.parameters():
        p.requires_grad_(False)
    model_ft, _ = inject_lora(model, 8, 16, cibles=("q_proj", "v_proj"))