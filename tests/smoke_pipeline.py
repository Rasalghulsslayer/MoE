import torch
from pathlib import Path
from utils.runtime import set_seed, get_device, setup_distributed
from model.transformer import Transformer
from training.pipeline import PIPE_CFG, Stage
import torch.distributed as dist

B = 16
T = PIPE_CFG.sliding_window

if __name__ == "__main__":

    rank, world_size = setup_distributed()

    set_seed(42)

    model = Transformer(PIPE_CFG)
    model.to(device=get_device("cpu"))

    stage = Stage.from_model(model, stage = rank, n_stages = world_size)

    set_seed(7)
    x, y = torch.randint(0, PIPE_CFG.vocab_size, (B, T), device=get_device("cpu")), torch.randint(0, PIPE_CFG.vocab_size, (B, T), device=get_device("cpu"))

    logits_solo, loss_solo = model(x, targets=y)
    loss_solo.backward()
    grads_solo = {id(p): p.grad.clone() for _, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()

    if rank == 0:
        acts = stage(idx = x)
        dist.send(acts, dst=1)
    elif rank == 1:
        acts = torch.empty((B, T, PIPE_CFG.d_model))
        dist.recv(acts, src=0)
        acts.requires_grad_(True)
        logits, loss = stage(activations = acts, target=y)
        loss.backward()
        dist.send(acts.grad, dst=0)

    if rank==0:
        grad_recu = torch.empty((B, T, PIPE_CFG.d_model))
        dist.recv(grad_recu, src=1)
        torch.autograd.backward(acts, grad_tensors=grad_recu)

dossier = Path("tests/smoke_results")
dossier.mkdir(exist_ok=True)                      

pipeline = {n: p.grad.clone() for n, p in stage.named_parameters()}
solo = {n: grads_solo[id(p)] for n, p in stage.named_parameters()}
verdict = all(torch.allclose(pipeline[n], solo[n], atol=1e-6) for n in pipeline)

torch.save({"rang": rank, "pipeline": pipeline, "solo": solo,
            "loss_solo": loss_solo.item()}, dossier / f"pipeline_r{rank}.pt")

print(f"[RANG {rank}] étage {rank+1}/2 | {len(pipeline)} tenseurs de gradients")
if rank == 0:
    print(f"[RANG 0] ||activations envoyées|| {acts.norm().item():.4f} | "
        f"||grad reçu|| {grad_recu.norm().item():.4f}")
if rank == 1:
    print(f"[RANG 1] loss pipeline {loss.item():.6f} | loss solo {loss_solo.item():.6f} | "
        f"identiques : {torch.allclose(loss, loss_solo, atol=1e-6)}")
print(f"[RANG {rank}] gradients pipeline == solo : {'OUI' if verdict else 'NON'}")


