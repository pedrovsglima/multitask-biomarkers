import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureAggFusion(nn.Module):
    def __init__(self, configs):
        super().__init__()

        # get dimensions from config
        common_dim = configs.feature_fusion.common_dim
        self.her2_has_common_dim = configs.feature_fusion.her2_has_common_dim
        fused_dim = configs.feature_fusion.fused_dim
        dropout = configs.feature_fusion.dropout

        self.aggregation = configs.feature_fusion.aggregation

        if configs.feature_fusion.individual_has_same_dim is not None:
            same_dim = configs.feature_fusion.individual_has_same_dim
            self.map_task_to_dim = { task: same_dim for task in ["er", "pr", "her2"] }
        else:
            self.map_task_to_dim = {
                "er": configs.feature_fusion.er_dim,
                "pr": configs.feature_fusion.pr_dim,
                "her2": configs.feature_fusion.her2_dim,
            }

        # get source and output information
        self.tasks = configs.feature_fusion.tasks

        self.sources = {}
        if configs.input.handcrafted_features.enable:
            self.sources["hand"] = configs.input.handcrafted_features.output_dim
        if configs.input.deep_features.enable:
            self.sources["deep"] = configs.input.deep_features.output_dim
        if configs.input.clinical_data.enable:
            self.sources["clinical"] = configs.input.clinical_data.output_dim

        # first layer: per-source common + task-specific
        self.first_layer = nn.ModuleDict()
        for source, dim in self.sources.items():
            # common projection
            if common_dim > 0:
                self.first_layer[f"{source}_common"] = nn.Linear(dim, common_dim)
            else:
                self.first_layer[f"{source}_common"] = None
            # task-specific projection
            for task in self.tasks:
                self.first_layer[f"{source}_{task}"] = nn.Linear(
                    dim, self.map_task_to_dim[task]
                )

        # second layer: after aggregation, task-specific transformation
        self.second_layer = nn.ModuleDict()
        for task in self.tasks:
            if task == "her2" and not self.her2_has_common_dim:
                in_dim = self.map_task_to_dim[task]
            else:
                in_dim = common_dim + self.map_task_to_dim[task]
            self.second_layer[task] = nn.Sequential(
                nn.Linear(in_dim, fused_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

    def aggregate(self, features):
        if self.aggregation == "sum":
            return torch.stack(features, dim=0).sum(dim=0)
        if self.aggregation == "mean":
            return torch.stack(features, dim=0).mean(dim=0)
        if self.aggregation == "max":
            return torch.stack(features, dim=0).max(dim=0).values
        raise ValueError(f"Unknown aggregation method: {self.aggregation}")

    def forward(self, x: dict):
        out = {}
        for task in self.tasks:
            features = []
            for source, feats in x.items():
                common = self.first_layer[f"{source}_common"](feats) if self.first_layer[f"{source}_common"] is not None else None
                specific = self.first_layer[f"{source}_{task}"](feats)
                if task == "her2" and not self.her2_has_common_dim:
                    source_feats = specific
                else:
                    source_feats = torch.cat([common, specific], dim=-1) if common is not None else specific
                features.append(source_feats)

            fused = self.aggregate(features)
            out[task] = self.second_layer[task](fused)
        return out

class DecisionLevelLogits(nn.Module):
    def __init__(self, configs):
        super().__init__()

        # get dimensions from config
        common_dim = configs.feature_fusion.common_dim
        self.her2_has_common_dim = configs.feature_fusion.her2_has_common_dim
        fused_dim = configs.feature_fusion.fused_dim
        dropout = configs.feature_fusion.dropout

        if configs.feature_fusion.individual_has_same_dim is not None:
            same_dim = configs.feature_fusion.individual_has_same_dim
            self.map_task_to_dim = { task: same_dim for task in ["er", "pr", "her2"] }
        else:
            self.map_task_to_dim = {
                "er": configs.feature_fusion.er_dim,
                "pr": configs.feature_fusion.pr_dim,
                "her2": configs.feature_fusion.her2_dim,
            }

        # get source and output information
        self.tasks = configs.feature_fusion.tasks

        self.sources = {}
        if configs.input.handcrafted_features.enable:
            self.sources["hand"] = configs.input.handcrafted_features.output_dim
        if configs.input.deep_features.enable:
            self.sources["deep"] = configs.input.deep_features.output_dim
        if configs.input.clinical_data.enable:
            self.sources["clinical"] = configs.input.clinical_data.output_dim

        # first layer: per-source common + task-specific
        self.first_layer = nn.ModuleDict()
        for source, dim in self.sources.items():
            # common projection
            if common_dim > 0:
                self.first_layer[f"{source}_common"] = nn.Linear(dim, common_dim)
            else:
                self.first_layer[f"{source}_common"] = None
            # task-specific projection
            for task in self.tasks:
                hidden_dim = self.map_task_to_dim[task]
                self.first_layer[f"{source}_{task}"] = nn.Linear(
                    dim, hidden_dim
                )

        # second layer: logits per task and source
        # (will be aggregated later in the prediction head)
        self.second_layer = nn.ModuleDict()
        for source in self.sources:
            for task in self.tasks:
                if task == "her2" and not self.her2_has_common_dim:
                    in_dim = self.map_task_to_dim[task]
                else:
                    in_dim = common_dim + self.map_task_to_dim[task]

                self.second_layer[f"{source}_{task}"] = nn.Sequential(
                    nn.Linear(in_dim, fused_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                    nn.Linear(fused_dim, 1),
                )

    def forward(self, x: dict):
        out = {}
        for task in self.tasks:
            for source, feats in x.items():
                common = self.first_layer[f"{source}_common"](feats) if self.first_layer[f"{source}_common"] is not None else None
                specific = self.first_layer[f"{source}_{task}"](feats)
                if task == "her2" and not self.her2_has_common_dim:
                    fused = specific
                else:
                    fused = torch.cat([common, specific], dim=-1) if common is not None else specific
                out[f"{source}_{task}"] = self.second_layer[f"{source}_{task}"](fused)
        return out
