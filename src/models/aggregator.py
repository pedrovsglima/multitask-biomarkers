import torch
import torch.nn as nn
from omegaconf import DictConfig

import src.models.feature_fusion as feature_fusion_module
import src.models.prediction_head as prediction_head_module
from src.models.encoder_monai import AVAILABLE_ENCODERS as IMAGE_ENCODERS
from src.models.deep_model import AVAILABLE_ENCODERS as DEEP_ENCODERS
from src.models.clinical_model import AVAILABLE_ENCODERS as CLINICAL_ENCODERS


class ModelAggregator(nn.Module):
    def __init__(self, configs):
        super().__init__()

        self.configs = configs
        self.num_sources = sum([configs.input.deep_features.enable, configs.input.handcrafted_features.enable, configs.input.clinical_data.enable])

        self.tasks = []
        if configs.tasks.er.enable:
            self.tasks.append("er")
        if configs.tasks.pr.enable:
            self.tasks.append("pr")
        if configs.tasks.her2.enable:
            self.tasks.append("her2")

        self.image_encoder, self.deep_encoder, self.handcrafted_encoder, self.clinical_encoder = self._build_encoders()
        self.fusion = self._build_fusion_layer()
        self.prediction_head = self._build_prediction_head()

    def forward(self, x_image, x_deep, x_clinical) -> dict:

        if x_image is None and x_deep is None and x_clinical is None:
            raise ValueError("At least one input tensor must be provided")

        predictions = {}
        embeddings = {}

        # deep features can be extracted from images or provided directly
        if x_image is not None:
            if isinstance(x_image, dict):
                x_image = torch.cat([x_image[channel] for channel in x_image], dim=1)
            embeds_image = self.image_encoder(x_image)
            embeds_deep_from_image = self.deep_encoder(embeds_image)
            embeddings["deep"] = embeds_deep_from_image
        elif x_deep is not None:
            embeds_deep = self.deep_encoder(x_deep)
            embeddings["deep"] = embeds_deep

        if x_clinical is not None:
            embeds_clinical = self.clinical_encoder(x_clinical)
            embeddings["clinical"] = embeds_clinical

        # fusion
        fused_features = self.fusion(embeddings)
        embeddings["fused"] = fused_features

        # final predictions
        pred_head = self.prediction_head(fused_features)
        for task in self.tasks:
            predictions[task] = pred_head[task] if task in pred_head else None

        return {
            "predictions": predictions,  # predictions for each task
            "embeddings": embeddings,  # intermediate embeddings
        }

    def _build_encoders(self):
        image_encoder = None
        deep_encoder = None
        handcrafted_encoder = None
        clinical_encoder = None

        if self.configs.input.deep_features.enable:
            input_dim = None
            if self.configs.input.deep_features.trainable:
                image_arch = self.configs.input.deep_features.model_feat
                if image_arch not in IMAGE_ENCODERS:
                    raise ValueError(f"Image encoder '{image_arch}' not available.")

                if "vit" in image_arch:
                    input_dim = self.configs.input[image_arch].hidden_size
                else:
                    input_dim = IMAGE_ENCODERS[image_arch]["feat_dim"]

                image_encoder = IMAGE_ENCODERS[image_arch]["model"](**self.configs.input)

            model_arch = self.configs.input.deep_features.model_arch
            if model_arch not in DEEP_ENCODERS:
                raise ValueError(f"Deep encoder '{model_arch}' not available.")
            if input_dim is None:
                raise ValueError("Define input_dim when image encoder is not used.")

            deep_encoder = DEEP_ENCODERS[model_arch](input_dim=input_dim, **self.configs.input.deep_features)

        if self.configs.input.clinical_data.enable:
            model_arch = self.configs.input.clinical_data.model_arch
            if model_arch not in CLINICAL_ENCODERS:
                raise ValueError(f"Clinical encoder '{model_arch}' not available.")

            clinical_encoder = CLINICAL_ENCODERS[model_arch](**self.configs.input.clinical_data)

        return image_encoder, deep_encoder, handcrafted_encoder, clinical_encoder

    def _build_fusion_layer(self):

        selected_fusion = self.configs.feature_fusion.selected_model
        fusion_params = self.configs.feature_fusion[selected_fusion] or {}
        fusion_config = {"selected_model": selected_fusion, "tasks": self.tasks, **fusion_params}
        self.configs.feature_fusion = DictConfig(fusion_config)

        fusion_layer = getattr(feature_fusion_module, selected_fusion)(self.configs)
        return fusion_layer

    def _build_prediction_head(self):

        if len(self.tasks) < 1:
            raise ValueError("No tasks enabled for prediction head")

        selected_head = self.configs.prediction_head.selected_model
        head_params = self.configs.prediction_head[selected_head] or {}
        head_config = {"selected_model": selected_head, "tasks": self.tasks, **head_params}
        self.configs.prediction_head = DictConfig(head_config)

        prediction_head = getattr(prediction_head_module, selected_head)(self.configs)
        return prediction_head
