import torch.nn as nn
import torch.nn.functional as F

class ClinicalEncoderBaseline(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

        assert "input_dim" in kwargs
        assert "hidden_dim" in kwargs
        assert "output_dim" in kwargs
        assert "dropout" in kwargs

        input_dim = kwargs["input_dim"]
        hidden_dim = kwargs["hidden_dim"]
        output_dim = kwargs["output_dim"]
        dropout = kwargs["dropout"]

        self.normalize_output = kwargs["normalize_output"]

        use_normalized_features = kwargs["use_normalized_features"]
        if use_normalized_features:
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
                nn.ReLU(),
            )
        else:
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
                nn.BatchNorm1d(output_dim),
                nn.ReLU(),
            )

    def forward(self, x):
        x = self.encoder(x)
        if self.normalize_output:
            x = F.normalize(x, p=2, dim=1)  # L2 normalization
        return x

AVAILABLE_ENCODERS = {
    "ClinicalEncoderBaseline": ClinicalEncoderBaseline,
}
