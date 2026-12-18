import torch
import time
import torch.nn as nn
from utils.runtime import set_seed, get_device, setup_distributed
from model.transformer import Transformer
from training.pipeline import PIPE_CFG, Stage
import torch.distributed as dist
from torch.distributed.pipelining import pipeline, SplitPoint, Schedule1F1B, PipelineStage

B = 16
m = 8
b = B // m
T = PIPE_CFG.sliding_window

if __name__ == "__main__":

    rank, world_size = setup_distributed()

    set_seed(42)

    model = Transformer(PIPE_CFG)
    model.to(device=get_device("cpu"))

    stage = Stage.from_model(model, rank, world_size)

    class StageAdapter(nn.Module):

        def __init__(self, stage):
            super().__init__()
            self.stage = stage

        def forward(self, x, target=None):
            if self.stage.first:
                return self.stage(idx=x)
            if self.stage.last:
                logits, loss = self.stage(activations=x, target=target)
                return loss / m
            return self.stage(activations = x)

    stage_pipe = PipelineStage(
        submodule = StageAdapter(stage),
        stage_index = rank,
        num_stages= world_size,
        device = get_device("cpu"),
    )

    set_seed(7)
    x, y = torch.randint(0, PIPE_CFG.vocab_size, (B, T), device=get_device("cpu")), torch.randint(0, PIPE_CFG.vocab_size, (B, T), device=get_device("cpu"))

    logits_solo, loss_solo = model(x, targets=y)
    loss_solo.backward()
    grads_solo = {id(p): p.grad.clone() for _, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()

    # Automatic staging : doesn't work : "RuntimeError: It seems that we cannot capture your model as a full graph. Typical reasons include graph breaks, data/shape-dependent control flow, or missing meta kernels for custom operators. You can use our manual pipeline interfaces, or try to fix the graph breaks, see https://pytorch.org/docs/stable/export.html"
    # pipe = pipeline(
    #     module=model,
    #     mb_args=x[:b,],
    #     split_spec={"layers.2": SplitPoint.BEGINNING}
    # )
    # print(f"[RANG {rank}] partitions tracees :\n{pipe}")

    # stage_pipe = pipe.get_stage(rank, device=get_device("cpu"))

    def loss_fn(logits, targets):
        return torch.nn.functional.cross_entropy(logits.view(-1, PIPE_CFG.vocab_size), targets.view(-1)) / m

    schedule = Schedule1F1B(stage_pipe, m, loss_fn=loss_fn)

    x_mbs = [(x[i*b:(i+1)*b],) for i in range(m)]
    y_mbs = [y[i*b:(i+1)*b] for i in range(m)]

    schedule.step(arg_mbs=x_mbs, target_mbs=y_mbs)


    stage_mod = pipe.get_stage_module(stage_idx=rank)
    pipeline = {n: p.grad.clone() for n, p in stage_mod.named_parameters()}
    solo = {n: grads_solo[id(p)] for n, p in stage_mod.named_parameters()}
    assert pipeline, "aucun gradient pipeline"
    verdict = all(torch.allclose(pipeline[n], solo[n], atol=1e-6) for n in pipeline)
    assert verdict, f"rang {rank} : gradients pipeline != solo"

    print(f"[RANG {rank}] etage {rank+1}/2 | {len(pipeline)} tenseurs de gradients"
        f"[RANG 1] loss pipeline {loss_mb.item():.6f} | loss solo {loss_solo.item():.6f} "
        f"| gradients == solo : {'OUI' if verdict else 'NON'}")

    dist.destroy_process_group()