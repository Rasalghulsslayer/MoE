import torch
import time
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

    stage = Stage.from_model(model, stage=rank, n_stages=world_size)

    set_seed(7)
    x, y = torch.randint(0, PIPE_CFG.vocab_size, (B, T), device=get_device("cpu")), torch.randint(0, PIPE_CFG.vocab_size, (B, T), device=get_device("cpu"))

    logits_solo, loss_solo = model(x, targets=y)
    loss_solo.backward()
    grads_solo = {id(p): p.grad.clone() for _, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()

    if rank == 0:
        # L'ordre CLASSIQUE 1F-then-1B (celui de Megatron) : celui qui
        # s'interbloquait avec des send/recv SYNCHRONES. Il vit ici parce
        # qu'aucune emission ne bloque : on poste tout, on attend APRES.
        en_vol = []
        pic = 0
        t0 = time.perf_counter()

        # warmup : 1 forward, emission non bloquante (rend la main)
        acts_0 = stage(idx=x[0:b])
        en_vol.append(acts_0)
        send_en_cours = dist.isend(acts_0, dst=1)

        # steady : 1F puis 1B
        for i in range(1, m):
            acts_i = stage(idx=x[i*b:(i+1)*b])       # calcule pendant que le send precedent s'ecoule
            en_vol.append(acts_i)
            pic = max(pic, len(en_vol))
            g = torch.empty((b, T, PIPE_CFG.d_model))
            recv_g = dist.irecv(g, src=1)            # poste le recv du grad AVANT tout wait
            send_suivant = dist.isend(acts_i, dst=1) # emet le micro i, rend la main
            recv_g.wait()                            # c'est ici seulement qu'on attend
            send_en_cours.wait()                     # emission precedente confirmee
            torch.autograd.backward(en_vol.pop(0), grad_tensors=g)
            send_en_cours = send_suivant

        # cooldown : dernier grad, puis on vide le DERNIER send en vol
        # (un isend jamais attendu = message potentiellement avorte a l'exit)
        g_end = torch.empty((b, T, PIPE_CFG.d_model))
        recv_end = dist.irecv(g_end, src=1)
        recv_end.wait()
        send_en_cours.wait()
        torch.autograd.backward(en_vol.pop(0), grad_tensors=g_end)
        t_fin = time.perf_counter()

    elif rank == 1:
        loss_mb = 0.
        # discipline de l'asynchrone : le buffer d'un isend doit vivre
        # jusqu'a son wait, sinon corruption. On garde les couples.
        en_vol = []
        for i in range(m):
            acts_i = torch.empty((b, T, PIPE_CFG.d_model))
            dist.recv(acts_i, src=0)
            acts_i.requires_grad_(True)
            y_i = y[i*b:(i+1)*b]
            logits, loss_i = stage(activations=acts_i, target=y_i)
            (loss_i/m).backward()
            en_vol.append((dist.isend(acts_i.grad, dst=0), acts_i.grad))
            loss_mb += loss_i/m
        for handle, _buf in en_vol:                  # on vide TOUTES les emissions avant de partir
            handle.wait()
        assert abs(loss_mb.item() - loss_solo.item()) < 1e-6, f"loss micro-batchs {loss_mb.item():.6f} != solo {loss_solo.item():.6f}"

    pipeline = {n: p.grad.clone() for n, p in stage.named_parameters()}
    solo = {n: grads_solo[id(p)] for n, p in stage.named_parameters()}
    assert pipeline, "aucun gradient pipeline"
    verdict = all(torch.allclose(pipeline[n], solo[n], atol=1e-6) for n in pipeline)
    assert verdict, f"rang {rank} : gradients pipeline != solo"

    print(f"[RANG {rank}] etage {rank+1}/2 | {len(pipeline)} tenseurs de gradients")
    if rank == 0:
        print(f"[RANG 0] total 1F1B async {t_fin - t0:.3f}s | pic in-flight {pic} "
              f"| gradients == solo : {'OUI' if verdict else 'NON'}")
    if rank == 1:
        print(f"[RANG 1] loss pipeline {loss_mb.item():.6f} | loss solo {loss_solo.item():.6f} "
              f"| gradients == solo : {'OUI' if verdict else 'NON'}")

    dist.destroy_process_group()