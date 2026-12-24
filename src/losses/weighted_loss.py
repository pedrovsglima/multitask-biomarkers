import torch
import torch.nn as nn

from src.losses.utils import build_loss_function

class WrapperWeightedLoss(nn.Module):
    def __init__(self, configs, model, device):
        super().__init__()

        self.configs = configs
        self.device = device

        self.tasks, self.loss_fns, self.loss_weights = build_loss_function(
            configs, device, init_weights=True,
        )

        # running stats per task
        self.use_running_stats = configs.tasks.use_running_stats
        self.momentum = configs.tasks.momentum
        self.eps = configs.tasks.eps

        self.is_task_initialized = {task: False for task in self.tasks}
        self.loss_scales = {
            task: torch.tensor(0.0, device=device) for task in self.tasks
        }

    def forward(self, preds, targets, train_mode=False):
        loss_dict = {}
        total_loss = 0.0

        for task in self.tasks:
            loss_fn = self.loss_fns[task]
            weight = self.loss_weights[task]

            raw_loss = loss_fn(preds[task], targets[task])

            if self.use_running_stats:
                scale = self.loss_scales[task]

                # initialize scale from first observed raw loss
                if not self.is_task_initialized[task]:
                    self.loss_scales[task] = raw_loss.detach()
                    self.is_task_initialized[task] = True
                    scale = self.loss_scales[task]

                # normalize only by scale
                norm_loss = raw_loss / (scale.detach() + self.eps)

                if train_mode:
                    new_scale = raw_loss.detach()
                    self.loss_scales[task] = (
                        self.momentum * scale + (1 - self.momentum) * new_scale
                    )
            else:
                norm_loss = raw_loss

            loss_dict[f"{task}_raw_loss"] = raw_loss
            loss_dict[f"{task}_loss"] = norm_loss
            loss_dict[f"{task}_weight"] = (
                weight.item() if not isinstance(weight, float) else weight
            )

            total_loss += weight * norm_loss

        loss_dict["total_loss"] = total_loss

        return loss_dict
