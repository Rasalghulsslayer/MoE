import torch
import time
from pathlib import Path
from utils.runtime import set_seed, get_device, setup_distributed
from model.transformer import Transformer
from training.pipeline import PIPE_CFG, Stage
import torch.distributed as dist

B = 16
m = 8
b = B // m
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
        actss = []
        t0 = time.perf_counter()
        x_0 = x[0:b]
        acts_0 = stage(idx=x_0)
        actss.append(acts_0)
        pic=1
        print(f"[{rank}] solo fait, {world_size} rangs attendus, premier échange...", flush=True)
        dist.send(acts_0, dst=1)
        for i in range (1,m):
            x_i = x[i*b:(i+1)*b]
            acts_i = stage(idx=x_i)
            actss.append(acts_i)
            pic = max(pic, len(actss))
            dist.send(acts_i, dst=1)
            grad_recu_i = torch.empty((b, T, PIPE_CFG.d_model))
            dist.recv(grad_recu_i, src=1)
            torch.autograd.backward(actss.pop(0), grad_tensors=grad_recu_i)
        grad_recu_end = torch.empty((b, T, PIPE_CFG.d_model))
        dist.recv(grad_recu_end, src=1)
        torch.autograd.backward(actss.pop(0), grad_tensors=grad_recu_end)
        t_fin = time.perf_counter()
    elif rank == 1:
        loss_mb = 0
        for i in range (m):
            acts_i = torch.empty((b, T, PIPE_CFG.d_model))
            print(f"[{rank}] solo fait, {world_size} rangs attendus, premier échange...", flush=True)
            dist.recv(acts_i, src=0)
            acts_i.requires_grad_(True)
            y_i = y[i*b:(i+1)*b]
            logits, loss_i = stage(activations = acts_i, target=y_i)
            (loss_i/m).backward()
            dist.send(acts_i.grad, dst=0)
            loss_mb += loss_i/m
        assert abs(loss_mb.item() - loss_solo.item()) < 1e-6, f"loss micro-batchs {loss_mb.item():.6f} != solo {loss_solo.item():.6f}"

    # dossier = Path("tests/smoke_results")
    # dossier.mkdir(exist_ok=True)                      

    pipeline = {n: p.grad.clone() for n, p in stage.named_parameters()}
    solo = {n: grads_solo[id(p)] for n, p in stage.named_parameters()}
    assert pipeline, "aucun gradient pipeline (acts écrasées au lieu d'une liste ?)"
    verdict = all(torch.allclose(pipeline[n], solo[n], atol=1e-6) for n in pipeline)
    assert verdict, f"rang {rank} : gradients pipeline != solo"

    # torch.save({"rang": rank, "pipeline": pipeline, "solo": solo,
    #             "loss_solo": loss_solo.item()}, dossier / f"pipeline_r{rank}.pt")

    print(f"[RANG {rank}] étage {rank+1}/2 | {len(pipeline)} tenseurs de gradients")
    if rank == 0:
        print(f"[RANG 0] ||activations envoyées|| {actss[0].norm().item():.4f} | "
            f"||grad reçu|| {grad_recu_i.norm().item():.4f}")
    if rank == 1:
        print(f"[RANG 1] loss pipeline {loss_mb.item():.6f} | loss solo {loss_solo.item():.6f} | "
            f"identiques : {torch.allclose(loss_mb, loss_solo, atol=1e-6)}")
    print(f"[RANG {rank}] gradients pipeline == solo : {'OUI' if verdict else 'NON'}")

    if rank == 0:
        print(f"[RANG 0] total 1F1B {t_fin - t0:.3f}s | "
            f"pic in-flight {pic} = {pic * acts_0.numel() * 4/1e6:.2f} Mo "
            f"(GPipe : pic 8 = 8,4 Mo)")
    if rank == 1:
        print(f"[RANG 1] in-flight 1 activation = {acts_i.numel() * 4/1e6:.2f} Mo (GPipe : 8)")

    dist.destroy_process_group()
