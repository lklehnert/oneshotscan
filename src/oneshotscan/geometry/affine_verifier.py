"""Learn local physical compatibility of within-photo affine observations."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from oneshotscan.geometry.affine_observations import (
    METADATA_SIZE,
    PATCH_EDGE,
    observation_features,
)


@dataclass(frozen=True)
class AffineVerifierConfig:
    context_channels: int = 96
    hidden_channels: int = 128
    use_rgb_context: bool = True

    def __post_init__(self):
        if type(self.use_rgb_context) is not bool:
            raise ValueError("The RGB-context ablation flag must be boolean")

        for size in (self.context_channels, self.hidden_channels):
            if type(size) is not int or size < 16 or size % 8:
                raise ValueError("Verifier widths must be multiples of eight >= 16")


class AffineObservationVerifier(nn.Module):
    """Score observed pair evidence without predicting a page coordinate map."""

    def __init__(self, config=AffineVerifierConfig()):
        super().__init__()
        self.config = config
        blocks = []
        previous = 4

        for channels in (24, 48, 64, config.context_channels):
            blocks.extend(
                (
                    nn.Conv2d(previous, channels, 3, stride=2, padding=1),
                    nn.GroupNorm(8, channels),
                    nn.GELU(),
                )
            )
            previous = channels

        self.context = nn.Sequential(*blocks)
        self.decision = nn.Sequential(
            nn.Linear(
                2 * config.context_channels + METADATA_SIZE, config.hidden_channels
            ),
            nn.GELU(),
            nn.Linear(config.hidden_channels, config.hidden_channels // 2),
            nn.GELU(),
            nn.Linear(config.hidden_channels // 2, 1),
        )

    def forward(self, patches, metadata):
        if (
            patches.ndim != 4
            or patches.shape[1:] != (8, PATCH_EDGE, PATCH_EDGE)
            or metadata.shape != (patches.shape[0], METADATA_SIZE)
        ):
            raise ValueError(
                "Verifier inputs must share a batch and RGB evidence frame"
            )

        if self.config.use_rgb_context:
            contexts = patches.reshape(-1, 4, PATCH_EDGE, PATCH_EDGE)
            features = self.context(contexts * 2 - 1).mean(dim=(-2, -1))
            features = features.reshape(-1, 2, self.config.context_channels)
        else:
            features = patches.new_zeros(
                (patches.shape[0], 2, self.config.context_channels)
            )

        combined = torch.cat(
            (
                features.mean(dim=1),
                (features[:, 0] - features[:, 1]).abs(),
                metadata,
            ),
            dim=1,
        )
        return self.decision(combined)[:, 0]

    @torch.inference_mode()
    def probabilities(self, photo, motifs, matches, *, batch_size=64):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Verifier inference needs a positive batch size")

        if not matches:
            return np.empty(0, dtype=np.float32)

        patches, metadata = observation_features(photo, motifs, matches)
        device = next(self.parameters()).device
        probabilities = []

        for start in range(0, len(matches), batch_size):
            selection = slice(start, start + batch_size)
            inputs = torch.as_tensor(patches[selection], device=device)
            evidence = torch.as_tensor(metadata[selection], device=device)
            logits = self(inputs, evidence)
            probabilities.append(logits.sigmoid().cpu().numpy())

        return np.concatenate(probabilities)


def save_affine_verifier(path, model, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "oneshotscan-affine-observation-verifier-v1",
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_affine_verifier(path, *, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if payload.get("schema") != "oneshotscan-affine-observation-verifier-v1":
        raise ValueError("Unknown affine-observation verifier checkpoint")

    model = AffineObservationVerifier(AffineVerifierConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval(), payload["metadata"]
