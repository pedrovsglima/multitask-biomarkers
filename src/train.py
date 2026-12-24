import sys
from pathlib import Path
import logging
import hydra
import torch

# include project root in sys.path
current_dir = Path(__file__).parent.resolve()
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

# utils
from src.utils.seed import set_seed
from src.utils.logger import setup_logger, total_trainable_params
from src.utils.optim import build_optimizer
from src.utils.dataloader import build_dataloader_train
from losses.weighted_loss import WrapperWeightedLoss
# handlers
from src.handlers.trainer import Trainer
from src.handlers.metrics import MetricsHandler
from src.handlers.wandb import WandbLogger
# models
from src.models.aggregator import ModelAggregator


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(config):

    logger = setup_logger(level=logging.DEBUG if config.trainer.logging.debug else logging.INFO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # set seed for reproducibility
    set_seed(config.trainer.params.seed)

    # define which dataset to use
    selected_dataset = config.dataset.selected
    logger.info("Selected dataset: %s", selected_dataset)

    # dataloader
    logger.info("Building dataloaders...")
    train_dataloader, val_dataloader = None, None
    if selected_dataset == "duke":
        train_dataloader, val_dataloader = build_dataloader_train(config)
    logger.info("Number of training samples: %d", len(train_dataloader.dataset))
    logger.info("Number of validation samples: %d", len(val_dataloader.dataset))

    # model
    model = None
    if selected_dataset == "duke":
        model = ModelAggregator(config)
    logger.info("Number of model parameters: %.2f M", total_trainable_params(model))

    # loss function
    loss_fn = WrapperWeightedLoss(config, model, device)

    # optimizers
    optimizer_model = build_optimizer(model.parameters(), config.trainer.optim.model_params)
    optimizers = {
        "model": optimizer_model,
    }

    # trainer
    metrics_handler = None
    if selected_dataset == "duke":
        metrics_handler = MetricsHandler(
            config.trainer.params.main_metric, config.trainer.params.metric_mode, logger
        )
    wandb_handler = WandbLogger(config, logger) if config.wandb.enable else None

    trainer = Trainer(
        model=model,
        train_loader=train_dataloader,
        val_loader=val_dataloader,
        loss_fn=loss_fn,
        optimizers=optimizers,
        device=device,
        metrics_handler=metrics_handler,
        num_epochs=config.trainer.params.epochs,
        logger=logger,
        wandb_handler=wandb_handler,
        configs=config
    )

    trainer.train()

    if config.wandb.enable:
        wandb_handler.finish()

if __name__ == "__main__":
    main()
