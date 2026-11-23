# V4 methods study: towards a complete scan pipeline

The end product should be an oriented photograph → safe page coordinates →
one original-RGB sampling → optional bounded illumination gain. Choose the
stages on different evidence from their final comparison. Do not introduce a
new default or call a result universally best based on these development sets.

## Stage candidates

* **Geometry:** frozen v4 is the identity-residual control. Train a small
  RGB-to-coordinate residual in the v4 material chart, not an image generator.
  Simulate known residual bows, ridges and shear with fixed borders, including
  exact identities. Compare a direct proposal, flip-consensus with half step,
  and no correction. For real photographs compose once in coordinates, keep
  all four v4 edges, and reject poles, locally folded grids, excessive shifts
  and lost photo support. Keep both geometric proxies (dense UVDoc coordinates,
  sparse fixed WarpDoc queries); report missing and unchanged cases separately.
* **Lighting:** compare raw, classical channelwise envelope, v4 neutral-smoothed
  and selected/gated control, and a small learned log-light field. Compare the
  learned neutral and RGB gains to separate shape from chromatic modeling.
  Train on mixed exposure, directional cast, hard/cast shadows, clipping/noise
  and clean cases. No RGB prediction or hallucinated pixels. Final gains remain
  bounded and keep unsupported pixels exactly unchanged.

## Data separation and combined evaluation

Training and synthetic validation use procedural text, tables and graphics with
disjoint seeds (not images or references from either tested archive). Select
weights on a fixed synthetic validation set, not the real evaluation. Deploy
separate frozen geometry and light parameters. On all 12 existing WarpDoc
digital pages, inject geometrical and photometric defects and evaluate the
stage combinations on the same known clean target. The clean profile is a
negative control. This is a controlled new perturbation experiment but the
document families were already used in repository development. Report absolute
geometric error, raw RGB, foreground/color, and valid fractions; do not choose a
different best arm per reference case.

Separately replay v4 on verified original WarpDoc and UVDoc photos available
locally. The real check must use exactly the frozen test queries and maps with
all evaluated photos reported. No warp-reference PSNR on real photos whose
matched digital versions differ in lighting, layout or pixel alignment. In a
combined candidate, render from the original and then apply gains; a synthetic
win cannot on its own nominate the best real-photo path.
