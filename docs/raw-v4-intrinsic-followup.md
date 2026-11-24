# Raw Scanner V4: real-pair and surface-light experiments

All results in this note hold V4's localized grid, predicted paper mask and
one bilinear sample of original RGB fixed. These are experimental light
fields, not replacements for text and not a change to the default scanner.

## Hypotheses

1. **Real shadows and real print matter.** Adapt the 192-pixel context model
   on Kligler train groups, without ever using its three test documents.
   Set the exposure gauge using the unshadowed part of each *training* pair.
   Reflected light estimates from dark JPEG pixels have weak supervision.
2. **A fold is not just a painted shadow.** Train a 256-pixel context model
   on analytic attenuation mixed with diffuse/ambient light on tilted
   facets and smooth creases. The additional loss uses known local deficits
   in the rendered field. It does not use darkness in the RGB image as
   evidence that something is a crease. The source simulator is not a
   mesh renderer: this does not simulate hidden paper or self-occlusion.
3. **Full-resolution observations can refine a prior.** Compare the low-res
   field with the observed paper envelope, not with arbitrary dark pixels.
   Fit a local residual conditioned on the prior so opposite sides of a hard
   fold need not share the same correction. Test a detail arm and an
   explicit white-paper exposure convention separately; paper stock color
   is not identifiable from a white point imposed after the fact.
   A separate ridge arm looks for a dark strip with a brighter shoulder and
   agreement between its far sides; a dark strip alone does not qualify.
4. **A known light change should not change the corrected contents.** Inject
   one known field into the real source photo while keeping the base photo,
   grid and paper support. Score the difference between the corrections of
   the original and the modified photo. This tests incremental stability,
   not ground-truth reflectance: a method that makes the same mistake in both
   images can score well. Report new saturation and error in known crease
   regions as well as the page mean.

## Reproducing the checkpoints and initial comparison

The public pair archive remains external. Do not publish Kligler imagery or
the adapted checkpoints without clarifying the license. For paired adaptation,
`natiCHW04/05` are validation; `natiCHW01/02/03` are forbidden anywhere in
training/adaptation. There are 246 train pairs and 26 validation pairs, as
well as their clean replays. The train archive hash is enforced by the code.

```sh
export PYTHONPATH=src:.
root=artifacts/raw-v4-intrinsic
python -m scripts.adapt_raw_v4_intrinsic \
  --initial "$root/train-v1/context/best.pt" \
  --output "$root/train-v2-paired" --steps 1800
python -m scripts.train_raw_v4_intrinsic \
  --output "$root/train-v3-surface" --family hybrid --mode context \
  --steps 2100 --edge 256 --train 1728 --validation 168 --seed 57293 \
  --validation-seed 18439 --detail-weight 0.2
for split in surface-stress procedural mixed-stress Jung Kligler uvdoc warpdoc; do
  python -m scripts.evaluate_raw_v4_intrinsic "$split" \
    --output "$root/eval-next/$split" \
    --weights "$root/train-v1/context/best.pt" "$root/train-v2-paired/best.pt" \
      "$root/train-v3-surface/context/best.pt" --labels context paired surface
done
```

The surface-stress images use a held-out seed (`173729`), but share the
surface simulator used in training; that split does not replace the separately
constructed mixed stress and real-document evaluations. UVDoc's registered
blank remains a proxy in the upstream compositing space, not a direct
measurement of reflectance. Jung and Kligler provide registered photometric
pairs but no outside-page RGB and no geometry test. WarpDoc provides real
source photos without a photometric ground truth.

Validation selected v2 at step 1400 (`4f350025f959…`) and v3 at step 1800
(`843ad8916a2f…`); the reports record full hashes. No evaluation score
selects a checkpoint.

## Results

Early absolute scene RGB MAE (lower is better, RGB in [0,1]):

| Stress group | Raw | v1 context | v2 real pairs | v3 surface |
|---|---:|---:|---:|---:|
| Procedural, all 96 | .11875 | .03439 | **.03291** | .04562 |
| Procedural, mixed | .24614 | **.04598** | .04798 | .07583 |
| Procedural, crease | .02287 | .02287 | .02280 | **.01784** |
| Surface, all 96 | .07095 | .07080 | .07390 | **.04931** |
| Surface, mixed | .12725 | .07952 | .07813 | **.05617** |
| Surface, crease | **.03067** | .07484 | .07985 | .05057 |
| Independent mixed stress, all 192 | .09779 | **.04053** | .04142 | .04400 |
| Independent mixed stress, internal | .28467 | .07035 | **.06901** | .07130 |
| Independent mixed stress, shared | .28467 | **.06196** | .06755 | .06265 |
| Jung (20 pairs) | .21443 | .10219 | **.10094** | .11617 |

The mixed-surface gain does not cancel the failure on isolated surface
creases. Also, a different model wins on analytic mixed light. Averaging
the families together would hide this change in failure modes.

On Jung the classical baseline still beats these relative fields (.08941).
The surface model also changes clean Jung replay by .11700, compared with
.01514 for v2 and .01948 for v1. Its worst Jung case, `rect_6`, increases
to .39017 vs .31638 for v2. The clean failure rejects a production switch
irrespective of the synthetic mixed-surface gain.

The [machine-readable reports](data/raw-v4-intrinsic-followup/) include
individual cases, context ablations, clipped output and, where known,
transmission errors. Neither learned model is a default recommendation.

The CPU field predictor now handles x86 guests without AVX without changing
the geometry backend. A live v1 replay of WarpDoc `fold-0001` at 760 pixels
produced a byte-identical raw scan, validity mask and backward map next to
the classical run. Its exported applied transmission reconstructed the raw
PNG in linear RGB with a maximum error of .00769 after both PNGs were
quantized. `rotate-0000` with `--rotate 90` also preserved all three files;
v1 requested an identity light field, so that case exercises orientation
and the no-op export, not successful correction of a shadow.

## Next experimental arms

`evaluate_raw_v4_intrinsic --refine-envelope` compares the relative envelope,
detail, ridge and white-paper variants without changing the scanner.
`evaluate_raw_v4_normal_light` compares a robust paper-plane fit with
geometry-derived normals, using held-out paper cells and an alignment gate;
the coefficients are not a calibrated physical light direction. The paired
`--recipe relight` uses train-only reference materials, simulated mixed light,
and a stronger penalty for changing clean values. These additional arms
require the independent benchmarks above, not just unit tests on constructed
creases or planes, before selecting an end-to-end profile.
