# Regional lighting on V4: stronger paper correction without bleaching print

Question: does it help to interpolate illumination gains using a source-only
paper-likeness prior, rather than use the same optical target for all pixels?
Keep geometry and the original scan fixed. Disagreement with the reference at
darkened ink, colored graphics, or sharp edges is not a paper-brightness win.

Compare raw, original classical and global limited chroma (the two v4
shortlisted arms). Add a positive, headroom-limited classical control with the
same cap as the regional arms; otherwise a win could just be a clipping effect.
Compare a fixed half blend in log gain, a soft tonal selector, and a selector
whose paper weight also requires nearby seed support. The tonal selector uses
the least corrected linear RGB channel as a conservative reflectance proxy;
smoothstep from 0.50 to 0.88. The support selector multiplies that weight by
the seed density (Gaussian sigma 0.8% of the short side, reaches full weight
at 30% density). Classic and global-chroma gains are estimated by the previous
code, fixed. New gains are capped at four, cannot darken or newly saturate pixels, and fade via
the inherited support masks. This is not true material segmentation.

Use the 50 registered UVDoc/v4 replays at long edge 760 and their previous
sRGB composition proxy. Test all published test pairs from the public
Jung and, if available, Kligler archives mirrored by the SD7K authors. Those
pairs have registered shadow-free references; they test transfer of the
lighting stage on already rectified images, not end-to-end geometrical
accuracy. The external targets and masks are never an inference input.
Use the published shadow masks only to split metrics; evaluate the unshadowed
target also as a no-shadow input. No threshold fit from either external test.

Report macro paired-case RGB/foreground/paper/color/gradient errors, clipping,
and shadow/non-shadow error separately. Keep per-case failures and absent
subsets. Do not infer foreground accuracy from pooled RGB alone. Produce a
real photo-to-scan comparison with one candidate and V4 raw, but do not promote
a default if the external comparisons do not support the tradeoff.

## Separate bright-paper anchor ablation

The regional family still targets a fixed white point. Test a different
hypothesis: match the illuminated part of the same page instead, retaining its
paper tone rather than whitening it. Use the existing morphological paper
estimate and distance confidence; anchor each channel at the 90th percentile
of that estimate over the paper seeds. Compare positive per-channel log ratios
(`relative-rgb`), those same ratios with a local attenuation gate
(`relative-rgb-gated`), and a gated achromatic ratio (`relative-neutral-gated`).
The gate is zero below 1.12× and full above 1.40× in linear light, smoothstep
in log between those points; it is applied before the same output headroom.
Keep the cap at 4× linear, and require estimated paper support as before.
This can only correct shadows that contain enough usable paper evidence; the
brightest remaining plateau need not be truly unshadowed. No target-dependent
method or fitted threshold. Evaluate on the same three panels and use clean
target replays to check whether apparent robustness is carried by identity.
