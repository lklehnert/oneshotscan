# V4 intrinsic illumination: train fields, not replacement scans

The target is visible document reflectance up to a chosen exposure, not a
whitened page by definition. The estimated illumination and the corrected
scan are separate artifacts. Keep the v4 geometry and the one bilinear RGB
sample from the original; estimate a dense field on a smaller source-photo
plane and pull **only the field** through the map. Paper support is the
predicted paper mask intersected with photo validity. No hidden-text recovery.

## Model and controls

- Learn dense log attenuation from pairs with the same printed content and
  different light. Contrast with crop-only inference, withholding pixels
  outside the paper and testing an independently trained masked model.
- Include clean and printed-lookalike negatives, tinted stock, color graphics,
  dark and deep shadows, separate hard steps / gradients / narrow creases,
  and several simultaneous effects. Light may be shared with the backdrop
  or independent of it; also randomize backdrop materials and false edges.
- Ground the full-resolution renderer in observed RGB: apply only a bounded
  multiplicative gain in linear sRGB, with explicit output headroom and an
  exact unsupported-pixel identity. Train/place selection is independent
  of public test references. Distinguish relative flat-field correction from
  an optional output exposure/white-paper choice; report both if offered.
- Compare raw, bounded classical, global chroma, relative RGB, the previous
  multiscale hand-built method where relevant, and learned candidates with
  and without actual source context. A held-out procedural validation set
  selects training checkpoints; the previous separately constructed mixed
  scene generator remains a distinct stress test.

## Required validation before recommending a pipeline

1. Show corrections for hard, diffuse, narrow and mixed shadows, including
   printed and clean negatives; report paper, color, foreground, gradients,
   identity, saturation, and worst cases rather than pooled RGB alone.
2. Score the 50 UVDoc registered-blank replays plus the 20 Jung and 28
   Kligler test pairs. Keep references out of inference. Keep real training
   data separate by document; do not acquire public test labels for training
   or tuning. If target exposure conventions differ, report actual and
   per-image exposure-aligned error separately, never replace the former.
3. Compare actual photo-to-V4 output on the frozen natural WarpDoc inputs.
   No photometric-reference claim where none exists. If a candidate loses
   materially on a common condition or damages clean pages/print, diagnose
   and refine; do not promote it on the strength of a synthetic average.
