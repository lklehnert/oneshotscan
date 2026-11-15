# Perspective augmentation and preservation control (before training)

The head/full controls have now been scored and regress UVDoc50. This follow-up
tests a *hypothesis*, not an established explanation: limited camera/appearance
coverage and loss of the published model's useful geometry may contribute.
No regression capture, WarpDoc reference, or development label enters training.
No gated Doc3D data is available or circumvented.

## Fixed experiment

Use the same immutable 512/64 UVDoc-final acquisition and exclusion policy as
`raw-scanner-v3-protocol.md` (manifest SHA256
`35bfb05f9380d9c796aeb6ab61713ccf3a218e848e3d276b3729f93937b2e927`).
Start afresh from the pinned published UVDoc model, not either fine-tuned
winner. Train all parameters except the auxiliary 3D head; freeze BN statistics.
AdamW, learning rate **5e-6**, weight decay 1e-4, batch four, clip norm ten,
seed 20261115, **2,000 updates**. Preserve a frozen copy of the initial model.

For each batch, compute the frozen teacher on unaugmented training RGB before
opening no additional labels. The native measured target and teacher map are
then subjected to exactly the same analytic forward source homography:

* uniform camera rotation ±25 degrees; perspective coefficients ±0.08;
* fit the transformed photograph into a random translated rectangle with
  independent normalized half-extents 0.65–0.98 inside the analysis canvas;
* probability 0.25 identity camera transform;
* endpoint-aligned inverse RGB resampling, fractional support, smooth random
  3×3-color background; no annotation is silently removed for being difficult;
* consistent independent horizontal/vertical source **and material** reflections;
* brightness 0.65–1.30, contrast 0.70–1.40, saturation 0–1.50, gamma 0.65–1.50,
  Gaussian noise standard deviation 0–0.02. Training appearance only.

The perspective operation changes source coordinates, **not material-node
order**. It has positive denominators and preserves handedness. RGB and labels
use the same forward/inverse matrix, endpoint convention and reflections.

Loss: the existing source-pixel SmoothL1(beta=1) + 0.1 first-derivative L1
against measured targets, plus **0.25 times the same loss against the frozen
teacher's transformed coordinates**. This deliberately competes with measured
supervision; it is a preservation control, not extra measured truth. Do not
alter the coefficient after seeing the regression suite. No generated RGB/text,
segmentation oracle, benchmark replay, or label-dependent chart selection.

## Selection and audit

Separate 4-update CUDA smoke, then a fresh full run. Save model/optimizer/RNG
and source/config/data identity atomically; resume only exact identities.
Evaluate the unaugmented 64 development captures at steps 0/500/1000/1500/2000.
Persist all predictions before opening development labels. Select **one global
checkpoint** by mean per-capture median source-coordinate error, including the
initial step, diagonal penalties for unsafe/out-of-bounds predictions, and
earliest ties. The split overlaps original pretraining; it is not independent
generalization. No target-minimized C4 or per-capture checkpoint selection.

After that choice, freeze all65 consumed regression captures for fixed fast,
balanced and framed arms before scoring, with unchanged v2 balanced/framed as
controls. Keep all rejects and all nodes; report tails and the development
fold-0001 case with both controls. No benchmark-based arm selector.
Only integrate a genuinely useful, adequately audited improvement. Otherwise
document the negative result and keep production v2 unchanged.

All training RGB is analysis-only. Any final scan must compose its coordinate
maps and sample the untouched EXIF-oriented source RGB once; validity remains
photo-bounds support, not visibility, segmentation, or confidence.
