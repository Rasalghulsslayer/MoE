import torch
from utils.runtime import set_seed, get_device, setup_distributed
from model.transformer import Transformer
from training.pipeline import PIPE_CFG, Stage
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
import torch.nn as nn

B = 16
m = 8
b = B // m
T = PIPE_CFG.sliding_window


# Adaptateur de signature : pipelining appelle le module d'un étage avec son entrée. Le dernier étage rend les LOGITS ; le target ne passe jamais dans le module : la loss est calculee par loss_fn au niveau du schedule.
class StageAdapter(nn.Module):
    def __init__(self, stage):
        super().__init__()
        self.stage = stage

    def forward(self, x):
        if self.stage.first:
            return self.stage(idx=x)
        if self.stage.last:
            logits, _ = self.stage(activations=x)
            return logits
        return self.stage(activations=x)

if __name__ == "__main__":

    rank, world_size = setup_distributed()

    set_seed(42)

    model = Transformer(PIPE_CFG)
    model.to(device=get_device("cpu"))

    stage = Stage.from_model(model, stage=rank, n_stages=world_size)

    stage_lib = PipelineStage(
            StageAdapter(stage),
            rank,                      
            torch.device("cpu"),
        )

    set_seed(7)
    x, y = torch.randint(0, PIPE_CFG.vocab_size, (B, T)), torch.randint(0, PIPE_CFG.vocab_size, (B, T))

    logits_solo, loss_solo = model(x, targets=y)
    loss_solo.backward()
    grads_solo = {id(p): p.grad.clone() for _, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()

    
    def loss_fn(logits, target):
        return torch.nn.functional.cross_entropy(
            logits.view(-1, PIPE_CFG.vocab_size), target.view(-1)
        )                                  # pas de /m -> déjà pris en compte 

    schedule = Schedule1F1B(stage_lib, m, loss_fn=loss_fn)

    arg_mbs = [(x[i*b:(i+1)*b],) for i in range(m)]     
    target_mbs = [y[i*b:(i+1)*b] for i in range(m)]     

    schedule.step(arg_mbs=arg_mbs, target_mbs=target_mbs)

    # # ---- verdict : memes gradients que le solo ? ----
    pipeline_grads = {n: p.grad for n, p in stage.named_parameters()}
    solo = {n: grads_solo[id(p)] for n, p in stage.named_parameters()}
    assert pipeline_grads and all(v is not None for v in pipeline_grads.values()), "grads manquants"

    n0 = list(pipeline_grads)[0]
    norm_p = pipeline_grads[n0].norm().item()
    norm_s = solo[n0].norm().item()
    ratio = norm_p / norm_s if norm_s > 0 else float("nan")
    verdict = all(torch.allclose(pipeline_grads[n], solo[n], atol=1e-6) for n in pipeline_grads)


    # reflexe du ratio de normes : facteur propre (0.125, 8, 16) = convention
    # de loss, n'importe quoi = bug. AVANT l'assert, pas apres.
    n0 = list(pipeline_grads)[0]
    norm_p = pipeline_grads[n0].norm().item()
    norm_s = solo[n0].norm().item()
    ratio = norm_p / norm_s if norm_s > 0 else float("nan")
    verdict = all(torch.allclose(pipeline_grads[n], solo[n], atol=1e-6) for n in pipeline_grads)

    print(f"[RANG {rank}] etage {rank+1}/2 | {len(pipeline_grads)} tenseurs de gradients | "
          f"||pipeline|| {norm_p:.4f} | ||solo|| {norm_s:.4f} | ratio {ratio:.3f} | "
          f"gradients == solo : {'OUI' if verdict else 'NON'}")

    assert verdict, f"rang {rank} : gradients pipeline != solo"

    dist.destroy_process_group()