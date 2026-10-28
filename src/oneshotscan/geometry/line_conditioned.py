"""Refine source coordinates using frozen predicted straight-content cues."""

from dataclasses import asdict

import torch

from oneshotscan.geometry.dense_map import DenseBackwardUNet, DenseMapConfig
from oneshotscan.geometry.latent_query import sample_latent_field
from oneshotscan.geometry.line_field import LineFieldConfig, LineFieldMap
from oneshotscan.geometry.rectified_residual import (
    RectifiedResidualConfig,
    RectifiedResidualMap,
)
from oneshotscan.geometry.straight_field import (
    StraightFieldConfig,
    StraightFieldMap,
)


class LineConditionedResidualMap(RectifiedResidualMap):
    def __init__(self, detector, config=None):
        if type(detector) not in (LineFieldMap, StraightFieldMap):
            raise ValueError(
                "Line refinement requires a trained line-field or straight-field model"
            )

        config = config or RectifiedResidualConfig()

        if detector.config.input_size != config.input_size:
            raise ValueError("Line detector and refiner input sizes must agree")

        self.detector_kind = (
            "horizontal" if type(detector) is LineFieldMap else "unoriented"
        )
        self.cue_channels = 2 if self.detector_kind == "horizontal" else 3
        self.condition_channels = 13 + self.cue_channels
        super().__init__(detector.coarse, config)
        self.detector = detector.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.detector.eval()
        return self

    @torch.no_grad()
    def coarse_condition(self, rgb, mask):
        if self.detector_kind == "horizontal":
            direction, confidence, condition, base_field = (
                self.detector.predict_line_fields(rgb, mask)
            )
        else:
            direction, confidence, condition, base_field = (
                self.detector.predict_structure(rgb, mask)
            )

        size = self.config.input_size
        coordinates = torch.linspace(
            0, 1, size, device=rgb.device, dtype=rgb.dtype
        )
        vertical, horizontal = torch.meshgrid(
            coordinates, coordinates, indexing="ij"
        )
        queries = torch.stack((horizontal, vertical), dim=-1)
        queries = queries.reshape(1, -1, 2).expand(rgb.shape[0], -1, -1)
        evidence = sample_latent_field(
            torch.cat((direction, confidence), dim=1), queries
        )
        evidence = evidence.transpose(1, 2).reshape(
            rgb.shape[0], self.cue_channels, size, size
        )
        return torch.cat((condition, evidence), dim=1), base_field

    def describe_mapping(self):
        return {
            "representation": "source-coordinate residuals conditioned on straight content",
            "source_features": "coarsely rectified foreground RGB and geometry",
            "structure_features": "predicted line direction and confidence",
            "detector_kind": self.detector_kind,
            "cue_channels": self.cue_channels,
            "line_detector_frozen": True,
            "coarse_model_frozen": True,
            "grid_hw": [self.config.grid_rows, self.config.grid_cols],
            "learned_rgb_output": False,
        }


def save_line_conditioned_checkpoint(path, model, metadata=None):
    torch.save(
        {
            "format": "oneshotscan-line-conditioned-map-v1",
            "config": asdict(model.config),
            "detector_kind": model.detector_kind,
            "detector_config": asdict(model.detector.config),
            "coarse_config": asdict(model.coarse.config),
            "state_dict": model.state_dict(),
            "metadata": metadata or {},
        },
        path,
    )


def load_line_conditioned_payload(payload):
    kind = payload.get("detector_kind", "horizontal")
    detector_types = {
        "horizontal": (LineFieldMap, LineFieldConfig),
        "unoriented": (StraightFieldMap, StraightFieldConfig),
    }

    if kind not in detector_types:
        raise ValueError("Unsupported straight-content detector kind")

    detector_type, config_type = detector_types[kind]
    detector = detector_type(
        DenseBackwardUNet(DenseMapConfig(**payload["coarse_config"])),
        config_type(**payload["detector_config"]),
    )
    model = LineConditionedResidualMap(
        detector, RectifiedResidualConfig(**payload["config"])
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload.get("metadata", {})
