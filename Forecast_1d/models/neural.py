"""Independent neural forecasters for paired sensible/latent flux series."""
from __future__ import annotations

from ..registry import LEVEL2
from .advanced import CalendarProjection

import torch
from torch import nn
import torch.nn.functional as F


def tcn_receptive_field(kernel_size, dilations):
    """Two stride-one causal convolutions per residual block."""
    return 1 + 2 * (kernel_size - 1) * sum(dilations)


def default_config(name: str, hidden_size: int | None = None,
                   dropout: float = 0.1, *, input_length: int | None = None) -> dict:
    """Compute default config for neural from ``name``, ``hidden_size``, ``dropout``."""
    if name in LEVEL2:
        from .advanced import advanced_config
        config = advanced_config(name, hidden_size, dropout)
        if name == "patchtst" and input_length is not None:
            config["preserve_calendar_scale"] = True
        return config
    if name == "mlp":
        hidden = [128, 64] if hidden_size is None else [
            int(hidden_size), max(8, int(hidden_size) // 2)
        ]
        return {"hidden_sizes": hidden, "dropout": float(dropout)}
    if name == "tcn":
        dilations = [1, 2, 4, 8]
        if input_length is not None:
            while tcn_receptive_field(3, dilations) < input_length:
                dilations.append(2 * dilations[-1])
        return {
            "channels": 32 if hidden_size is None else int(hidden_size),
            "kernel_size": 3,
            "dilations": dilations,
            "dropout": float(dropout),
        }
    if name == "gru":
        return {
            "hidden_size": 64 if hidden_size is None else int(hidden_size),
            "num_layers": 1,
            "dropout": float(dropout),
        }
    raise ValueError(f"Unknown neural model: {name}")


class MLPForecaster(nn.Module):
    """Flattened-history MLP with a direct multi-horizon output."""

    def __init__(self, input_length: int, horizon: int, hidden_sizes,
                 dropout: float, input_channels: int = 2, calendar_channels: int = 0):
        """Initialize MLPForecaster with ``input_length``, ``horizon``, ``hidden_sizes``, ``dropout``, ``input_channels``."""
        super().__init__()
        layers = []
        width = input_length * input_channels
        for hidden in hidden_sizes:
            layers.extend([
                nn.Linear(width, int(hidden)),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            width = int(hidden)
        layers.append(nn.Linear(width, horizon * 2))
        self.network = nn.Sequential(*layers)
        self.horizon = horizon
        self.calendar_projection = CalendarProjection(calendar_channels)

    def forward(self, x, future_calendar=None):
        """Apply the MLPForecaster transformation to the input tensors."""
        forecast = self.network(x.reshape(x.shape[0], -1)).reshape(
            x.shape[0], self.horizon, 2
        )
        return self.calendar_projection(forecast, future_calendar)


class CausalConv1d(nn.Module):
    """One-dimensional convolution with left-only temporal padding."""

    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        """Initialize Causal Conv1d with ``in_channels``, ``out_channels``, ``kernel_size``, ``dilation``."""
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            dilation=dilation, padding=0
        )

    def forward(self, x):
        """Apply the Causal Conv1d transformation to the input tensors."""
        return self.conv(F.pad(x, (self.left_padding, 0)))


class TemporalResidualBlock(nn.Module):
    """PyTorch module implementing the Temporal Residual Block architecture or layer."""
    def __init__(self, channels, kernel_size, dilation, dropout):
        """Initialize Temporal Residual Block with ``channels``, ``kernel_size``, ``dilation``, ``dropout``."""
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x):
        """Apply the Temporal Residual Block transformation to the input tensors."""
        residual = x
        y = self.dropout(self.activation(self.conv1(x)))
        y = self.dropout(self.activation(self.conv2(y)))
        return self.activation(y + residual)


class TCNForecaster(nn.Module):
    """Causal dilated TCN with a direct multi-horizon output head."""

    def __init__(self, horizon: int, channels: int, kernel_size: int,
                 dilations, dropout: float, input_channels: int = 2,
                 calendar_channels: int = 0):
        """Initialize TCNForecaster with ``horizon``, ``channels``, ``kernel_size``, ``dilations``, ``dropout``, ``input_channels``."""
        super().__init__()
        self.input_projection = nn.Conv1d(input_channels, channels, kernel_size=1)
        self.blocks = nn.Sequential(*[
            TemporalResidualBlock(channels, kernel_size, int(d), dropout)
            for d in dilations
        ])
        self.head = nn.Linear(channels, horizon * 2)
        self.horizon = horizon
        self.calendar_projection = CalendarProjection(calendar_channels)

    def forward(self, x, future_calendar=None):
        # Input is [batch, time, channels].
        """Apply the TCNForecaster transformation to the input tensors."""
        y = self.input_projection(x.transpose(1, 2))
        y = self.blocks(y)
        forecast = self.head(y[:, :, -1]).reshape(x.shape[0], self.horizon, 2)
        return self.calendar_projection(forecast, future_calendar)


class GRUForecaster(nn.Module):
    """Single-layer GRU followed by a direct multi-horizon output head."""

    def __init__(self, horizon: int, hidden_size: int, num_layers: int,
                 dropout: float, input_channels: int = 2,
                 calendar_channels: int = 0):
        """Initialize GRUForecaster with ``horizon``, ``hidden_size``, ``num_layers``, ``dropout``, ``input_channels``."""
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, horizon * 2)
        self.horizon = horizon
        self.calendar_projection = CalendarProjection(calendar_channels)

    def forward(self, x, future_calendar=None):
        """Apply the GRUForecaster transformation to the input tensors."""
        sequence, _ = self.gru(x)
        last = self.dropout(sequence[:, -1])
        forecast = self.head(last).reshape(x.shape[0], self.horizon, 2)
        return self.calendar_projection(forecast, future_calendar)


def build_model(name: str, input_length: int, horizon: int,
                config: dict | None = None, input_channels: int = 2,
                calendar_channels: int = 0) -> nn.Module:
    """Instantiate the model selected by its registered identifier and configuration."""
    config = config or default_config(name)
    if name in LEVEL2:
        from .advanced import advanced_model
        return advanced_model(name, input_length, horizon, input_channels, config,
                              calendar_channels=calendar_channels)
    if name == "mlp":
        return MLPForecaster(
            input_length, horizon, config["hidden_sizes"], config["dropout"],
            input_channels=input_channels, calendar_channels=calendar_channels
        )
    if name == "tcn":
        return TCNForecaster(
            horizon, config["channels"], config["kernel_size"],
            config["dilations"], config["dropout"],
            input_channels=input_channels, calendar_channels=calendar_channels
        )
    if name == "gru":
        return GRUForecaster(
            horizon, config["hidden_size"], config["num_layers"],
            config["dropout"], input_channels=input_channels,
            calendar_channels=calendar_channels
        )
    raise ValueError(f"Unknown neural model: {name}")
