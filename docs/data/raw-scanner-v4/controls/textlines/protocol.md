# Raw v4: measured ink baselines after offline OCR grouping

This is a new, source-only hypothesis after the fixed pose/iteration comparison.
Its motivation is not a successful old physical probe: that probe returned
identity everywhere. Offline Tesseract word/line grouping may provide more
reliable baseline correspondences than the earlier ridge tracker. Preliminary
diagnosis on the five consumed cases finds many confident English word groups
on random-0001 but none meeting the line criteria on the other four. This is a
serious applicability limitation, not permission to loosen criteria to force
a change on those cases. They remain in the comparison as explicit fallbacks.

The engine is Tesseract5.5.4 with Fedora's English4.1.0 traineddata, run offline,
PSM3, one process and at most two threads,60-second deadline per view, metadata
budget2MiB per view. Record executable/traineddata hashes and engine version.
All four quarter-turn analysis views use identical settings. Select the most
words of confidence>=70 and length>=2, earliest rotation on a tie, without
reference text. This selects only an analysis view; the final material chart
does **not** rotate. Recognized characters never enter output RGB.

Within each word rectangle, Otsu dark-ink components with height>=half word
height, width<=80% word width and area>=3 give a median ink bottom; at least
three components required. Each line needs five such measurements and35% page
width span. At least eight whole lines,60 points and40% vertical coverage are
required. This is restricted to sufficiently legible, predominantly dark text;
not a claim of script-independent typography or layout recovery.

A boundary-zero cubic B-spline field (9x13 full nodes,77 interior coefficients)
models vertical baseline curvature in1200-long-edge analysis pixels. Remove
each line's independent intercept/slope from both observations and design;
fit with second-coefficient-difference penalty0.5 and ridge0.005, eight Huber
IRLS iterations with delta1pixel. Spatially ordered alternating WHOLE lines
cross-fit both directions. Each held-out clipped-RMS baseline residual must
start>=1pixel and decrease>=10%; clip residual squares at16 but retain all
observations. A favorable self-fit alone cannot authorize correction.

Fit all lines only after that gate. Invert the forward line-straightening field
with six fixed-point steps, require normalized replay error<=1e-5. Corrections
must move0.02%-1% in the material domain. Compose an89x61 endpoint map with the
ordinary framed prediction, preserving boundary coordinates. Apply the already
fixed v4 cell-orientation, corresponding-area-ratio and support-loss guards.
Failed OCR, gates or geometry return the exact45x31 framed map with a reason.

Experiment input is the original RGB plus its ordinary, already frozen v2
framed predicted map, not a reference/known template. No GPU model is replaced
by a CPU fallback: this new OCR/spline algorithm is itself a CPU method. Freeze
all65 outputs before reference scoring; retain both v2 controls, all cases and
undefined sparse scores. Use the unchanged fixed-chart v3 scorer and all-output
original-RGB/support replay audit. Retain the five consumed cases explicitly.
Do not tune thresholds on their reference scores or call this a dense truth
measurement. No new reference-minimized C4 search, RGB generation, whitening,
text replacement, denoising or recovery of invisible pixels.
