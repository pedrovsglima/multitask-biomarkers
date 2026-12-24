import torch
import torch.nn as nn


def get_loss_function(loss_name, **kwargs):
    device = kwargs.get("device", torch.device("cpu"))

    if loss_name == "bce_logits":
        if kwargs["pos_class_weight"] is not None:
            pos_weight = torch.tensor([kwargs["pos_class_weight"]], dtype=torch.float, device=device)
        else:
            pos_weight = None
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    raise ValueError(f"Unknown loss type: {loss_name}")

def build_loss_function(configs, device, init_weights=False):
    tasks = []
    loss_fns = nn.ModuleDict()
    loss_weights = {}

    if configs.tasks.er.enable:
        loss_fns["er"] = get_loss_function(
            loss_name=configs.tasks.er.loss.type,
            **configs.tasks.er.loss,
            device=device,
        )
        tasks.append("er")
        if init_weights:
            loss_weights["er"] = configs.tasks.er.loss_weight

    if configs.tasks.pr.enable:
        loss_fns["pr"] = get_loss_function(
            loss_name=configs.tasks.pr.loss.type,
            **configs.tasks.pr.loss,
            device=device,
        )
        tasks.append("pr")
        if init_weights:
            loss_weights["pr"] = configs.tasks.pr.loss_weight

    if configs.tasks.her2.enable:
        loss_fns["her2"] = get_loss_function(
            loss_name=configs.tasks.her2.loss.type,
            **configs.tasks.her2.loss,
            device=device,
        )
        tasks.append("her2")
        if init_weights:
            loss_weights["her2"] = configs.tasks.her2.loss_weight

    return tasks, loss_fns, loss_weights
