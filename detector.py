import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    """
    Deep autoencoder for anomaly detection.
    Encoder compresses input into latent space; decoder reconstructs.
    High reconstruction error = likely anomaly.
    """

    def __init__(
        self,
        input_dim: int = 10,
        encoding_dims: list = None,
        latent_dim: int = 2,
        activation: str = "relu",
    ):
        super().__init__()
        if encoding_dims is None:
            encoding_dims = [16, 8, 4]

        act_fn = {"relu": nn.ReLU, "tanh": nn.Tanh, "leaky_relu": nn.LeakyReLU}[
            activation
        ]

        # --- Encoder ---
        encoder_layers = []
        prev = input_dim
        for dim in encoding_dims:
            encoder_layers.append(nn.Linear(prev, dim))
            encoder_layers.append(act_fn())
            prev = dim
        encoder_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        # --- Decoder ---
        decoder_layers = []
        prev = latent_dim
        for dim in reversed(encoding_dims):
            decoder_layers.append(nn.Linear(prev, dim))
            decoder_layers.append(act_fn())
            prev = dim
        decoder_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward()."""
        return self.forward(x)
