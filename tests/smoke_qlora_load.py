import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


if __name__ == "__main__":

    #classic model
    print(f"Base : {torch.mps.current_allocated_memory()}")
    nom = "croissantllm/CroissantLLMBase"      
    tok = AutoTokenizer.from_pretrained(nom)
    model = AutoModelForCausalLM.from_pretrained(nom, dtype=torch.float16, device_map="mps")
    print(f"Model + Base: {torch.mps.current_allocated_memory()}")

    #generate
    ids = tok("La tour Eiffel se trouve", return_tensors="pt").to("mps")
    out = model.generate(**ids, max_new_tokens=25)
    print(tok.decode(out[0]))

    #clean the cache
    del model
    torch.mps.empty_cache()

    #quantified model
    print(f"New Base : {torch.mps.current_allocated_memory()}")
    bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    )
    model_q = AutoModelForCausalLM.from_pretrained(nom, quantization_config=bnb, device_map="mps")
    print(f"Quantified Model + Base: {torch.mps.current_allocated_memory()}")

    #generate
    ids = tok("La tour Eiffel se trouve", return_tensors="pt").to("mps")
    out = model_q.generate(**ids, max_new_tokens=25)
    print(tok.decode(out[0]))