import torch
from utils.runtime import set_seed, get_device, setup_distributed
from model.transformer import Transformer
from training.pipeline import PIPE_CFG, Stage
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleInterleaved1F1B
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

    #Ancienne version non applicable aux schedules interleaved.
    #stage = Stage.from_model(model, stage=rank, n_stages=world_size)

    n_chunks = 2
    n_virt = world_size * n_chunks

    chunks = []
    for c in range(n_chunks):
        v = rank + c * world_size          # rang 0 : v = 0, 2 ; rang 1 : v = 1, 3
        chunks.append(Stage(
            PIPE_CFG,
            nn.ModuleList([model.layers[v]]),    # la couche v du modele
            stage=v, n_stages=n_virt,            # first/last derives de v : ca marche
            embed_tokens=model.embed_tokens if v == 0 else None,
            rope=model.rope if v == 0 else None,
            norm=model.norm if v == n_virt - 1 else None,
            lm_head=model.lm_head if v == n_virt - 1 else None,
        ))
    print(f"[RANG {rank}] etages virtuels v = {[c.stage for c in chunks]} "
          f"(couches {[c.stage for c in chunks]})")

    # stage_lib = PipelineStage(
    #         StageAdapter(stage),
    #         rank,                         #Ancienne version non applicable aux schedules interleaved.
    #         world_size,        
    #         torch.device("cpu"),
    #     )

    stages_lib = [PipelineStage(StageAdapter(ch), ch.stage, n_virt, torch.device("cpu"))
                 for ch in chunks]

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

    schedule = Schedule1F1B(stages_lib, m, loss_fn=loss_fn)

    arg_mbs = [(x[i*b:(i+1)*b],) for i in range(m)]     
    target_mbs = [y[i*b:(i+1)*b] for i in range(m)]     

    schedule.step(arg_mbs=arg_mbs, target_mbs=target_mbs)

    # Ancienne version, non applicable aux schedules interleaved
    # # ---- verdict : memes gradients que le solo ? ----
    # # les parametres sont ceux de TON Stage (enveloppe sans copie) :
    # # PipelineStage n'est pas un nn.Module et n'expose pas named_parameters.
    # pipeline_grads = {n: p.grad for n, p in stage.named_parameters()}
    # solo = {n: grads_solo[id(p)] for n, p in stage.named_parameters()}
    # assert pipeline_grads and all(v is not None for v in pipeline_grads.values()), "grads manquants"

    pipeline_grads = {}
    solo = {}
    for ch in chunks:
        for n, p in ch.named_parameters():
            pipeline_grads[n] = p.grad
            solo[n] = grads_solo[id(p)]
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