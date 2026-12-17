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
        t0 = time.perf_counter()
        actss = []
        for i in range (m):
            x_i = x[i*b:(i+1)*b]
            acts_i = stage(idx=x_i)
            actss.append(acts_i)
            dist.send(acts_i, dst=1)
        t_fin_fwd = time.perf_counter()
        for i in range(m):
            grad_recu_i = torch.empty((b, T, PIPE_CFG.d_model))
            dist.recv(grad_recu_i, src=1)
            if i == 0:
                t_premier_grad = time.perf_counter()
            torch.autograd.backward(actss[i], grad_tensors=grad_recu_i)
        t_fin = time.perf_counter()
    elif rank == 1:
        actss, losses = [], []
        for i in range (m):
            acts_i = torch.empty((b, T, PIPE_CFG.d_model))
            dist.recv(acts_i, src=0)
            acts_i.requires_grad_(True)
            y_i = y[i*b:(i+1)*b]
            logits, loss_i = stage(activations = acts_i, target=y_i)
            actss.append(acts_i)
            losses.append(loss_i)
        for i in range (m):
            (losses[i]/m).backward()
            dist.send(actss[i].grad, dst=0)
        loss_mb = sum(losses)/m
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
        bulle = t_premier_grad - t_fin_fwd
        total = t_fin - t0
        print(f"[RANG 0] fill {t_fin_fwd-t0:.3f}s | bulle {bulle:.3f}s | "
            f"drain {t_fin-t_premier_grad:.3f}s | fraction bulle {bulle/total:.1%} "
            f"(théorique 11,1 %)")

        octets = sum(a.numel() for a in actss) * 4
        print(f"[RANG 0] fill garde {len(actss)} activations = {octets/1e6:.1f} Mo")

    dist.destroy_process_group()