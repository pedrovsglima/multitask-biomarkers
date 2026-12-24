from collections import defaultdict
import torch
import torch.nn as nn


class IndependentHead(nn.Module):
    def __init__(self, configs):
        super().__init__()

        common_embed_size = configs.feature_fusion.fused_dim
        independent_dim = configs.prediction_head.independent_dim
        dropout = configs.prediction_head.dropout

        self.tasks = configs.prediction_head.tasks

        if independent_dim == 1:
            self.prediction_heads = nn.ModuleDict({
                task: nn.Linear(common_embed_size, 1)
                for task in self.tasks
            })
        else:
            # independent MLP for each task
            self.prediction_heads = nn.ModuleDict({
                task: nn.Sequential(
                    nn.Linear(common_embed_size, independent_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(independent_dim, 1)
                )
                for task in self.tasks
            })

    def forward(self, x):

        if isinstance(x, torch.Tensor):
            outputs = {
                task: head(x).squeeze(-1)
                for task, head in self.prediction_heads.items()
            }
            return outputs

        if isinstance(x, dict):
            outputs = {
                task: head(x[task]).squeeze(-1)
                for task, head in self.prediction_heads.items()
            }
            return outputs

        raise ValueError("Input must be a tensor or a dictionary of tensors")

class DecisionLevelHead(nn.Module):
    def __init__(self, configs):
        super().__init__()

        self.aggregation = configs.prediction_head.aggregation
        self.tasks = configs.prediction_head.tasks

    def aggregate(self, preds):
        if self.aggregation == "mean":
            return torch.stack(preds, dim=0).mean(dim=0)
        if self.aggregation == "sum":
            return torch.stack(preds, dim=0).sum(dim=0)
        if self.aggregation == "max":
            return torch.stack(preds, dim=0).max(dim=0).values
        raise ValueError(f"Unknown aggregation method: {self.aggregation}")

    def forward(self, x):
        preds = defaultdict(list)
        for task in self.tasks:
            for source in x:
                if source.endswith(f"_{task}"):
                    preds[task].append(x[source])
        outputs = {task: self.aggregate(preds[task]).view(-1) for task in self.tasks}
        return outputs
