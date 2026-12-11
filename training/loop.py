from tokenizer.tokenizer import encode, decode, build_vocab
from tokenizer.tokenizer import load_tokenizer
from model.config import ModelConfig, DEV, TEST_AUX
from model.transformer import Transformer
from model.generate import generate
from model.moe import MoE
from training.dataset import get_batch, make_sequences, load_tokens, sample_indices, get_batch_from_indices
from training.schedule import get_lr
from training.train_config import TrainConfig
from training.checkpoint import load_checkpoint, save_checkpoint
from utils.runtime import set_seed, get_device, setup_distributed, is_main_process
from pathlib import Path

import numpy as np
import torch
import math
import matplotlib.pyplot as plt
import seaborn as sns
import time


def train_step(model: Transformer, x: torch.Tensor, y: torch.Tensor, k: int = 1) -> float:
    """Un unique pas d'entraînement"""
    _, loss = model(x, targets=y)
    loss = loss / k
    loss.backward()
    return loss.item()

def train(cfg: ModelConfig, schedule: TrainConfig, batch_size: int, n_steps: int, corpus: str, k: int=1, device_pref=None, resume_from = None):
    """Boucle d'entrainement complète"""

    dist = setup_distributed(device_pref)
    device = get_device(device_pref)

    # first_batch = True

    assert batch_size % k == 0, "Mauvaise entrée pour batch_size et k, veuillez choisir batch_size multiple de k."

    if resume_from is None:
        set_seed(42)

    rng = np.random.default_rng()
    model = Transformer(cfg) 
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=schedule.base_lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda = lambda step: get_lr(step, schedule)/schedule.base_lr)
    train_loss = []

    if resume_from is not None:
        print(f"Reprise de l'entrainement à partir de {resume_from}")
        data = load_checkpoint(resume_from)

        if data["config"] != cfg:
            raise ValueError("Ce checkpoint n'est pas compatible avec la configuration")
        
        i = data["step"]
        model.load_state_dict(data["model"])
        optimizer.load_state_dict(data["optimizer"])
        scheduler.load_state_dict(data["scheduler"])
        rng.bit_generator.state = data["rng_numpy"]
        torch.set_rng_state(data["rng_torch"])
        train_loss = data["train_loss"]
    else: 
        rng = np.random.default_rng(42)
        i=0


    raw_model = model
    if dist is not None:
        model = torch.nn.parallel.DistributedDataParallel(raw_model)
        

    tokens = load_tokens(f"data/tokens/train_{corpus}.bin")
    sequences = make_sequences(tokens, cfg.context_length)
    val_tokens = load_tokens(f"data/tokens/val_{corpus}.bin")
    val_sequences = make_sequences(val_tokens, cfg.context_length)
    val_loss = []

    t_1 = time.perf_counter()

    t_steps = []

    loss=0
    
    optimizer.zero_grad(set_to_none=True)

    if dist is not None:
        epoch = 0
        slice = sample_indices(len(sequences), dist[0], dist[1], epoch)
        cursor = 0

    while (i < (n_steps // k * k)):
        i+=1

        t_step_beg = time.perf_counter()

        if dist is not None:
            if cursor + int(batch_size/k) > len(slice):
                epoch+=1
                slice = sample_indices(len(sequences), dist[0], dist[1], epoch)
                cursor = 0
            indices = slice[cursor:cursor + int(batch_size/k)]
            # if first_batch:
            #     print(f"[BATCH0] rank {dist[0]} : {int(indices.sum())}")
            #     first_batch=False
            x, y = get_batch_from_indices(sequences, indices)
            cursor += int(batch_size/k)
        else:
            x, y = get_batch(sequences, int(batch_size/k), rng)

        x = x.to(device)
        y = y.to(device)

        loss += train_step(model, x, y, k=k)

        t_step_end = time.perf_counter()

        t_steps.append(t_step_end - t_step_beg)

        if i % k == 0:
            train_loss.append(loss)
            loss = 0
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)


            if is_main_process(dist):
                t_2 = time.perf_counter()
                print("\n")
                print(f"===Modèle en cours d'entrainement, step: {i} / {n_steps}===")
                print(f"Learning rate : {scheduler.get_last_lr()}")
                print(f"Perte d'entrainement actuelle : {train_loss[-1]}")
                print(f"Temps d'entrainement du dernier micro-batch : {t_2 - t_step_beg} secondes")
                print(f"Temps d'entrainement total : {t_2 - t_1} secondes")
                if isinstance(raw_model.layers[-1].mlp, MoE):
                    stats = [l.mlp.routing_stats() for l in raw_model.layers]
                    aux_moy = sum(a for a,_ in stats) / len(stats)
                    f_max = max(fm for _,fm in stats)
                    print(f"MoE - aux {aux_moy:.2f}; charge max {f_max:.2f} / {1/cfg.n_experts:.2f}")
                print("\n")
                
                save_checkpoint(i, raw_model, optimizer, scheduler, rng, train_loss, cfg, schedule, save_every=250)
                eval_every = 20
                n_batches = 10
                if i % eval_every == 0 or i  == (n_steps // k * k): #eval_every multiple de k
                    vl = evaluate(raw_model, val_sequences, n_batches, batch_size // k, device)
                    val_loss.append(vl)
                    print(f"Perte d'évaluation actuelle : {(vl)}")
                    print(f"Perplexité associée : {math.exp(vl)}")

                generate_every = 100
                if i % generate_every == 0 or i  == (n_steps // k * k): #generate_every multiple de k
                    set_seed(42)
                    merges, pattern, specials = load_tokenizer(Path("artifacts/tokenizer/fr_code_32k.json"))
                    idx = torch.tensor(encode("Le cha", merges, pattern)).view(1,-1)
                    idx = idx.to(device)
                    print(decode(generate(raw_model, idx, max_new_tokens=50, temperature=0.8, top_k=5, top_p=10).squeeze(0).tolist(), build_vocab(merges, specials)))

    if dist:
        torch.distributed.destroy_process_group()

    return train_loss, val_loss, (sum(t_steps) / len(t_steps))



def plot_loss(losses, val_losses=None, window=20):
    """Graph de la loss train (+ val si fournie)."""
    mean = [
        sum(losses[max(0, i - window + 1):i + 1]) / (i - max(0, i - window + 1) + 1)
        for i in range(len(losses))
    ]
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5))
    sns.lineplot(x=range(len(losses)), y=losses, color="#a8c8e8", linewidth=1, label="loss brute")
    sns.lineplot(x=range(len(losses)), y=mean, color="#1a3a6b", linewidth=2, label=f"moyenne mobile ({window})")

    if val_losses:
        # val est clairsemée : positions réparties uniformément sur l'axe des steps
        steps_val = [int((j + 1) * len(losses) / len(val_losses)) for j in range(len(val_losses))]
        sns.lineplot(x=steps_val, y=val_losses, color="#c8553d", marker="o", linewidth=1.5, label="loss val")

    plt.xlabel("Step")
    plt.ylabel("Cross-entropy")
    plt.title("Loss train / validation")
    plt.legend()
    plt.show()


def evaluate(model, sequences, n_batches, batch_size, device, rng=None):
    """Loss moyenne sur n_batches tirés du corpus de validation"""

    if rng is None:
        rng = np.random.default_rng(42)

    model.eval()
    val_loss = 0

    with torch.no_grad():
        for _ in range (n_batches):
            x, y = get_batch(sequences, batch_size, rng)
            _, loss = model(x.to(device), y.to(device))
            val_loss += loss.item()

    model.train()
    return val_loss/n_batches   


if __name__ == "__main__":

    # dist = setup_distributed()
    # print(dist)
    # if dist is not None:
    #     torch.distributed.destroy_process_group()

    cfg = TEST_AUX
    schedule = TrainConfig()
    B = 40
    n_steps = schedule.max_steps
    corpus = "fr"
    train_loss, val_loss, _ = train(cfg, schedule, B, n_steps, corpus, k=4, device_pref="cpu")
    plot_loss(train_loss, val_losses=val_loss)







