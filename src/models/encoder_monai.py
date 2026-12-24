import torch.nn as nn
from monai.networks.nets import ViT

class ViTMonai(nn.Module):

    def __init__(self, **kwargs):
        super().__init__()

        # number of input channels
        self.input_channels = len(kwargs["deep_features"].get("input_channels", ["post_1"]))

        # selected model
        self.selected_model = kwargs["deep_features"]["model_feat"]

        # configs for selected model
        self.vit_config = dict(kwargs["monai_vit"])
        self.vit_config["pos_embed_type"] = str(self.vit_config["pos_embed_type"])

        # input dimensions
        self.spatial_dims = kwargs["deep_features"].get("spatial_dims", 0)
        assert self.spatial_dims in [2, 3], f"spatial_dims must be 2 or 3, got {self.spatial_dims}"

        self.vit_config.update(kwargs[self.selected_model])
        self.vit_config.update({
            "spatial_dims": self.spatial_dims,
            "in_channels": self.input_channels,
            "img_size": kwargs["trainable_backbone"]["expected_input_size"],
            "num_classes": 1,  # dummy value, will be removed
        })
        self.backbone = self._build_backbone()

    def _build_backbone(self):
        backbone = ViT(**self.vit_config)
        backbone.classification_head = nn.Identity()  # remove classification head for feature extraction
        return backbone

    def forward(self, x):
        if self.spatial_dims == 2 and x.dim() == 5:
            # remove singleton depth dimension for 2D ViT models
            x = x.squeeze(2)

        expected_dims = 4 if self.spatial_dims == 2 else 5
        if x.dim() != expected_dims:
            raise ValueError(f"Expected {expected_dims}D tensor, got {x.dim()}D tensor with shape {x.shape}")

        out = self.backbone(x)
        if isinstance(out, tuple):
            return out[0]
        return out

AVAILABLE_ENCODERS = {
    "vit_s16": {"model": ViTMonai, "feat_dim": 384},
}
