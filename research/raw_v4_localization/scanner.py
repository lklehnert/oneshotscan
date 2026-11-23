"""Opt-in scanner using the frozen localization rescue, not a new default."""

from oneshotscan.pipeline.raw_scan import RawScanner
from research.raw_v4_localization.predictor import LocalizedGridPredictor


class LocalizedRawScanner(RawScanner):
    """Keep the ordinary renderer and safety checks; replace only analysis."""

    def __init__(self, checkpoint, mask_checkpoint, *, device="cpu"):
        super().__init__(
            checkpoint,
            device=device,
            quality="framed",
            mask_checkpoint=mask_checkpoint,
        )
        framed = self.predictor
        self.mask_checkpoint_sha256 = framed.foreground.checkpoint_sha256
        self.predictor = LocalizedGridPredictor(framed.predictor, framed.foreground)

    def scan(
        self,
        photo,
        *,
        long_edge=2400,
        aspect_ratio=None,
        rotate=0,
        crop="none",
        render_device="cpu",
    ):
        result = super().scan(
            photo,
            long_edge=long_edge,
            aspect_ratio=aspect_ratio,
            rotate=rotate,
            crop=crop,
            render_device=render_device,
        )
        result["diagnostics"].update(
            backend="uvdoc-localization-rescue-experimental-v4",
            quality="localized-experimental",
            mask_checkpoint_sha256=self.mask_checkpoint_sha256,
            independent_segmentation_accuracy_known=False,
        )
        return result
