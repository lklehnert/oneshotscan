# V4 source-light experiment: does a shadow continue onto the surroundings?

Keep V4 Localized geometry, the raw RGB sampling rule and the target choice
separate. The hypothesis is deliberately narrow: a roughly straight cast
shadow that crosses the page can leave similar, same-sign *relative* light
steps on paper and on both sides of the surrounding surface. Absolute table
color is never a white-balance or exposure reference. The correction estimates
only the missing neutral light at that edge; it is not a document recoloring
or a general shadow detector.

Compare three photograph-domain decisions: `paper-edge` sees only the predicted
page; `shared-edge` also requires matching exterior support on both ends of the
line; `shared-over-relative` falls back to the earlier source-independent
relative correction if that check abstains. Compare to raw, classical,
positive bounded-classical and the earlier gated relative RGB arm. Keep the
same original photograph, V4 map, photo support and projected predicted-paper
mask. Inference cannot see a reference image, annotated shadow, or semantic
mask. The controlled scenes supply their known synthetic paper mask in place
of the frozen prediction; real photographs use the earlier frozen predictions.

At up to 640 pixels long edge, search straight local contrast transitions
with Canny/Hough on neutral log lightness. Probe paired positions on both
sides, avoiding the paper boundary and requiring a majority of common-sign
steps. The exterior decision requires an exterior interval before and after
the paper interval, each with compatible sign and strength. The fixed gates
are in the implementation. Fit a short ramp on the measured edge profile from
inside the paper. Project a single neutral gain, capped and headroom-limited,
through the same backward grid. Synthesize no pixel content. Treat unobserved
shadows, dominant diffuse light, curved edges, indistinct borders and small
surroundings as out of scope for this particular hypothesis.

Evaluate controlled matched scenes with a known unshadowed document: shared
hard and soft edges, shadows confined to paper or backdrop, a material boundary
with similar apparent edges, diffuse lighting, clean exposure, and narrow
photo margins. Separate clean/foreground-color changes and adverse cases; do
not optimize aggregate scores with arbitrary weights. Confirm transfer on the
50 previously registered UVDoc replays, and show natural WarpDoc photographs
with archived V4 prediction and correction side-by-side. The latter have no
matched photometric target; neither a contour overlay nor a visual preference
counts as measured reflectance accuracy. Report abstention explicitly.

## Complementary smooth-light ablation

A straight edge is not a model for gradual shadows. Independently test an
affine plane in *source-domain log luminance*. The 85th percentile of tiles
entirely on each surface reduces the influence of small dark print. Fit the
paper and backdrop separately with fixed robust residual weighting; compare
their slopes, never their unknown albedo intercepts. Accept a paper plane only
with a sufficient span of observed tiles, supported attenuation range, and
small fit residual. `shared-smooth` also requires evidence from a compatible
backdrop trend. Both use the paper's bright 90th percentile as their anchor.
Compare to `paper-smooth` without backdrop evidence, and include smooth light
shared by both surfaces, smooth lighting only on the paper, and a smooth
albedo gradient on both (deliberately ambiguous) as additional controls.

## Mixed pages: folds, gradients and creases

The frozen geometric warp does not fix a physical crease or recover hidden
content. Here a sharp fold is represented photometrically by a page-confined
step; a crease is a finite narrow dark trough; the broad gradient covers the
whole photograph. Measure all components together as well as individually.
First remove at most one fitted sharp step from the **analysis** image. Fit
the broad plane on that residual, then estimate a bounded narrow trough from
the difference between two morphological envelopes of the new residual.
The fine envelope suppresses narrow ink-like valleys; the wide one uses only
interior neighborhoods. Neither reconstruction changes the raw image; their
sum is a capped gain field pulled back by the same V4 warp. Compare
`crease-only`, `mixed-paper` (no backdrop required), and `mixed-context`
(prefer a confirmed sharp edge but allow an internal one; require backdrop
confirmation for the broad plane). Include a closely matched printed-band
control. A single-image model cannot in general tell an achromatic printed
band from an identical crease shadow.
