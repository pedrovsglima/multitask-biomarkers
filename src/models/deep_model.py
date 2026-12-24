import torch.nn as nn
import torch.nn.functional as F


class DeepEncoderBaseline(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

        assert "input_dim" in kwargs, "input_dim must be specified"
        assert "output_dim" in kwargs, "output_dim must be specified"
        assert "dropout" in kwargs, "dropout must be specified"

        input_dim = kwargs["input_dim"]
        output_dim = kwargs["output_dim"]
        dropout = kwargs["dropout"]

        self.normalize_output = kwargs["normalize_output"]

        if input_dim > 1024:
            hidden_dim1 = input_dim // 2
            hidden_dim2 = input_dim // 4
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim1),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim1, hidden_dim2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim2, output_dim)
            )
        else:
            hidden_dim1 = kwargs.get("hidden_dim", max(input_dim // 2, output_dim))
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim1),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim1, output_dim),
                nn.ReLU(),
            )

    def forward(self, x):
        x = self.encoder(x)
        if self.normalize_output:
            x = F.normalize(x, p=2, dim=1)  # L2 normalization
        return x

AVAILABLE_ENCODERS = {
    "DeepEncoderBaseline": DeepEncoderBaseline,
}
