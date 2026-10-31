"""A non-neural learned RGB kernel operator for complete page geometry."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class KernelConfig:
    coarse_edge: int = 24
    detail_edge: int = 48
    grid_hw: tuple[int, int] = (89, 61)
    ridge: float = 0.001

    def __post_init__(self):
        if (
            type(self.coarse_edge) is not int
            or type(self.detail_edge) is not int
            or not 4 <= self.coarse_edge <= 64
            or not self.coarse_edge <= self.detail_edge <= 128
            or len(self.grid_hw) != 2
            or any(
                type(size) is not int or not 3 <= size <= 257 for size in self.grid_hw
            )
            or not np.isfinite(self.ridge)
            or self.ridge <= 0
        ):
            raise ValueError("Invalid RGB kernel operator configuration")


def rgb_kernel_features(photo, config=KernelConfig()):
    """Measure appearance and texture derivatives without training a feature net."""
    photo = as_float_image(photo, copy=False)

    if photo.ndim != 3 or photo.shape[-1] != 3:
        raise ValueError("RGB kernel features require a color photograph")

    coarse = cv2.resize(
        photo, (config.coarse_edge, config.coarse_edge), interpolation=cv2.INTER_AREA
    )
    detail = cv2.resize(
        photo, (config.detail_edge, config.detail_edge), interpolation=cv2.INTER_AREA
    )
    gray = detail @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    highpass = gray - cv2.GaussianBlur(gray, (0, 0), 1.5)
    derivative_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8
    derivative_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8
    derivative_x = cv2.resize(
        derivative_x,
        (config.coarse_edge, config.coarse_edge),
        interpolation=cv2.INTER_AREA,
    )
    derivative_y = cv2.resize(
        derivative_y,
        (config.coarse_edge, config.coarse_edge),
        interpolation=cv2.INTER_AREA,
    )
    return np.concatenate(
        (coarse.ravel(), highpass.ravel(), derivative_x.ravel(), derivative_y.ravel())
    ).astype(np.float32)


def squared_distances(first, second):
    first, second = np.asarray(first, np.float32), np.asarray(second, np.float32)

    if first.ndim != 2 or second.ndim != 2 or first.shape[1] != second.shape[1]:
        raise ValueError("Kernel feature matrices must have matching dimensions")

    result = (
        (first * first).sum(axis=1)[:, None]
        + (second * second).sum(axis=1)[None]
        - 2 * first @ second.T
    ) / first.shape[1]
    return np.maximum(result, 0)


def file_hash(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


class RGBKernelOperator:
    def __init__(
        self,
        config,
        feature_mean,
        feature_scale,
        centers,
        coefficients,
        output_mean,
        bandwidth_squared,
    ):
        self.config = config
        self.feature_mean = np.asarray(feature_mean, np.float32)
        self.feature_scale = np.asarray(feature_scale, np.float32)
        self.centers = np.asarray(centers, np.float32)
        self.coefficients = np.asarray(coefficients, np.float32)
        self.output_mean = np.asarray(output_mean, np.float32)
        self.bandwidth_squared = float(bandwidth_squared)
        expected_features = config.coarse_edge**2 * 5 + config.detail_edge**2
        expected_outputs = int(np.prod(config.grid_hw)) * 2 + 1

        if (
            self.centers.ndim != 2
            or self.centers.shape[1] != expected_features
            or len(self.centers) < 1
            or self.feature_mean.shape != (expected_features,)
            or self.feature_scale.shape != (expected_features,)
            or self.coefficients.shape != (len(self.centers), expected_outputs)
            or self.output_mean.shape != (expected_outputs,)
            or not np.isfinite(self.bandwidth_squared)
            or self.bandwidth_squared <= 0
            or (self.feature_scale <= 0).any()
            or any(
                not np.isfinite(array).all()
                for array in (
                    self.feature_mean,
                    self.feature_scale,
                    self.centers,
                    self.coefficients,
                    self.output_mean,
                )
            )
        ):
            raise ValueError("Kernel operator arrays violate the model schema")

    def predict_features(self, features):
        features = np.asarray(features, dtype=np.float32)
        standardized = (features - self.feature_mean) / self.feature_scale
        distances = squared_distances(standardized, self.centers)
        weights = np.exp(-distances / (2 * self.bandwidth_squared))
        outputs = weights @ self.coefficients + self.output_mean
        grid = outputs[:, :-1].reshape(-1, *self.config.grid_hw, 2)
        return grid, outputs[:, -1]

    def predict(self, photo):
        features = rgb_kernel_features(photo, self.config)[None]
        grid, log_aspect = self.predict_features(features)
        return grid[0], float(log_aspect[0])

    def save(self, path, *, provenance):
        path = Path(path)

        if path.suffix != ".npz":
            raise ValueError("Kernel numerical checkpoints require the .npz suffix")

        if path.exists() or path.with_suffix(".json").exists():
            raise ValueError("Preserve the existing learned kernel model")

        np.savez_compressed(
            path,
            feature_mean=self.feature_mean,
            feature_scale=self.feature_scale,
            centers=self.centers,
            coefficients=self.coefficients,
            output_mean=self.output_mean,
        )
        metadata = {
            "schema": "oneshotscan-rgb-kernel-operator-v1",
            "configuration": asdict(self.config),
            "bandwidth_squared": self.bandwidth_squared,
            "arrays_sha256": file_hash(path),
            "provenance": provenance,
        }
        path.with_suffix(".json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        )

    @classmethod
    def load(cls, path):
        path = Path(path)
        metadata = json.loads(path.with_suffix(".json").read_text())

        if (
            metadata.get("schema") != "oneshotscan-rgb-kernel-operator-v1"
            or file_hash(path) != metadata["arrays_sha256"]
        ):
            raise ValueError("The learned kernel model has changed or is unsupported")

        configuration = dict(metadata["configuration"])
        configuration["grid_hw"] = tuple(configuration["grid_hw"])

        with np.load(path, allow_pickle=False) as arrays:
            return cls(
                KernelConfig(**configuration),
                arrays["feature_mean"],
                arrays["feature_scale"],
                arrays["centers"],
                arrays["coefficients"],
                arrays["output_mean"],
                metadata["bandwidth_squared"],
            )
