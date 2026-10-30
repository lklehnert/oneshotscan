# Optical cues for document geometry

The scanner still needs mapping error below 1 pixel median and 2 pixels p95 in
original source-photo coordinates across all 126 development captures. Rejected
captures and unsupported points retain their penalties. None of the proposals
below has a scanner accuracy result.

This investigation tests cast shadows and optical blur as sources of geometric
evidence. Atlas retrieval, statistical-shape fitting and the earlier geometry
models are outside this plan. Their artifacts remain historical evidence.

Every proposed scanner receives one ordinary unmarked RGB photograph. Camera
parameters, page dimensions, boundaries and geometry annotations are unavailable
to inference. Final scans must sample the original photograph and retain the
illumination-correction stage. No model may replace document content.

## Cast-shadow correspondences without ML

A raised page edge can cast a displaced shadow on the supporting surface. Under
a point light, the light source, page point and corresponding shadow point lie
on one line in three dimensions. Their perspective image projections are also
collinear. Several correct pairs therefore constrain the projected light
position without supplied camera calibration.

The proposed detector finds the page through RGB contrast, samples outward
intensity profiles and searches for a dark band followed by recovery to the
surrounding background. A uniformly dark background does not provide that
band-and-recovery evidence. Candidate scores use contrast, band width and
stability under small changes of sampling position. A robust line-intersection
fit tests whether pairs agree on a projected light position. Broad area lights,
multiple lights, textured backgrounds and contact shadows may defeat this model.

The first experiment will select candidates from RGB alone on all 126 captures.
It will retain captures with no candidates, report boundary coverage and show
actual selected locations on the three common examples. Geometry labels may be
read only after selection for diagnostic scoring. The captures do not provide
verified shadow correspondences or light positions, so agreement with a fitted
light position cannot establish correspondence accuracy.

Before developing a complete geometric solver, an ambiguity test must determine
whether different interior page shapes can preserve the observed boundary and
shadow constraints while changing rectification by more than 2 source pixels.
If so, this cue needs additional image evidence to constrain those regions.

[Shadows Shed Light on 3D Objects](https://ar5iv.labs.arxiv.org/html/2206.08990)
models shadow formation and jointly searches shape, pose and light position. It
finds multiple shapes consistent with a shadow and uses learned object priors.
Its ShapeNet-trained prior is outside the permitted training corpus and will
not be used here. Its volumetric reconstruction results do not establish
subpixel document mapping accuracy.

## A learned shadow-association model

A new ML candidate would score associations between page-edge points and
candidate shadow points. It would also estimate uncertainty in the projected
light position. These outputs would feed the geometric constraints above. The
network would have no page-coordinate regression head or frozen coarse mapper.

Training would use only checked Doc3D/UVDoc geometry and RGB assets. A separately
verified renderer would generate training shadow associations under varied
lights and supporting-plane configurations. A synthetic shadow is a training
augmentation, not an additional inference observation. No external pretrained
shadow detector or shape generator is part of this proposal.

Training is conditional on two tests: the renderer must reproduce analytic
point-light projections, and a perfect-association diagnostic must constrain
geometry sufficiently. Real-photo shadow detection must then be evaluated
separately; successful rendering alone does not show that the proposed model
can identify those shadows in photographs.

[DeepShadow](https://arxiv.org/abs/2203.15065) reconstructs depth and normals from
photometric-stereo shadow maps. Its use of “one-shot” does not establish that
those observations can be obtained from one ordinary RGB photograph. This
scanner will not require a lighting sequence.

## Defocus as a separate hypothesis

Local edge blur can depend on distance from the focal plane. A heuristic could
estimate edge-spread widths, fit shared optical parameters and recover candidate
depths. A distinct learned candidate could estimate a blur field and a posterior
over those optical parameters before geometric reconstruction. Both would need
to separate defocus from printed edge shape, motion blur and image processing.

[Camera-Independent Single Image Depth Estimation from Defocus Blur](https://arxiv.org/html/2311.13045v1)
explicitly models camera-dependent blur and a near/far depth ambiguity. Its
camera adaptation uses camera parameters; its proposed calibration obtains
extra images of a calibration pattern. That calibration procedure is outside
this scanner's inference contract. Any new model here would have to infer or
marginalize the unknown optical parameters from the single photograph.

The first data check is whether the training and evaluation compositions contain
physical defocus on their printed edges. UVDoc compositions apply a texture to
an already captured blank-page image. Consequently, those newly composed ink
edges have not passed through the capture optics. Their resampling blur cannot
automatically be treated as a depth-dependent optical measurement. This limits
a direct blur-to-depth interpretation and must be tested before training.

These are cue and representation experiments. A promising complete scanner must
still run the fixed full-126 native evaluation, preserve all four page sides,
infer proportions and orientation, and save the same three native-resolution
examples with original-source replay checks.
