"""RGB-only geometry from learned verification of measured affine relations."""

import hashlib
from pathlib import Path

import numpy as np

from oneshotscan.geometry.affine_chart import AffineRelation
from oneshotscan.geometry.affine_verifier import load_affine_verifier
from oneshotscan.geometry.repeated_motifs import source_affine
from oneshotscan.pipeline.affine_relation_scanner import AffineRelationScanner


class VerifiedAffineScanner(AffineRelationScanner):
    def __init__(self, checkpoint, *, device="cpu", **settings):
        super().__init__(**settings)
        checkpoint = Path(checkpoint)
        self.verifier, metadata = load_affine_verifier(checkpoint, device=device)
        threshold = metadata.get("threshold")

        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (float, int))
            or not np.isfinite(threshold)
            or not 0 < threshold < 1
        ):
            raise ValueError(
                "A trained observation verifier needs a calibrated threshold"
            )

        self.threshold = float(threshold)
        self.uses_learned_weights = True
        self.model_hashes = {
            "affine_observation_verifier": hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest()
        }
        self.receipt.update(
            method="learned local evidence verification and classical integrable chart",
            uses_learned_weights=True,
            uses_ml_runtime=True,
            uses_learned_rgb_context=self.verifier.config.use_rgb_context,
            learned_outputs="probability that an observed relative affine agrees with paper geometry",
            shared_components="RGB contrast boundary, motif registration, chart solve and renderer",
            coarse_learned_mapper_used=False,
            calibrated_probability_threshold=self.threshold,
            classifier_identity_sha256=metadata.get("identity_sha256"),
            calibration_scope="capture-separated observations within training data",
            calibration_shape_independence_established=False,
        )

    def select_relations(self, photo, motifs, matches):
        probabilities = self.verifier.probabilities(photo, motifs, matches)

        if (
            probabilities.shape != (len(matches),)
            or not np.isfinite(probabilities).all()
            or ((probabilities < 0) | (probabilities > 1)).any()
        ):
            raise ValueError("Learned observation probabilities are invalid")

        order = sorted(
            range(len(matches)),
            key=lambda index: (
                -float(probabilities[index]),
                -matches[index].correlation,
                matches[index].first,
                matches[index].second,
            ),
        )
        relations, selected_indices = [], []

        for index in order:
            probability = float(probabilities[index])

            if probability < self.threshold:
                continue

            match = matches[index]
            affine = source_affine(motifs[match.first], motifs[match.second], match)[
                :2, :2
            ]

            if (
                not np.isfinite(affine).all()
                or np.linalg.det(affine) <= 1e-8
                or np.linalg.cond(affine) > 20
            ):
                continue

            confidence = probability / (1 + match.inverse_cycle_rms) ** 2
            relations.append(
                AffineRelation(
                    motifs[match.first].source_xy.copy(),
                    motifs[match.second].source_xy.copy(),
                    affine.copy(),
                    float(np.clip(confidence, 0.01, 1)),
                )
            )
            selected_indices.append(index)

            if len(relations) == self.maximum_relations:
                break

        return relations, {
            "rule": "trained local physical-compatibility verifier",
            "threshold": self.threshold,
            "candidate_probabilities": probabilities.tolist(),
            "selected_candidate_indices": selected_indices,
            "requires_triangle_cycle": False,
            "source_affine_condition_limit": 20,
        }
