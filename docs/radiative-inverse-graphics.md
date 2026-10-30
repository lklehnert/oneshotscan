# Diffuse interreflection as geometry evidence

This experiment tests how much geometry can be recovered from light reflected
between folded parts of a page. It is a synthetic feasibility diagnostic. It
evaluates zero benchmark captures and provides no scanner accuracy result. The
scanner target remains below 1 pixel median and 2 pixels p95 in native
source-photo coordinates across all 126 development captures, including failures
and unsupported points.

## Radiometric model

The model divides a diffuse surface into triangular facets. A transport matrix
records the fraction of light exchanged between visible facets. The solver
computes multiple reflections from `B = rho * (D + F @ B)`, where `B` is outgoing
light, `rho` is reflectance, `D` is direct incident light and `F` is the transport
matrix. Tests check reciprocity, energy conservation, analytic two-patch solutions
and gradients on CPU and CUDA.

The candidate page is a parabolic cylinder. Changing its height preserves its
projected facet locations under the diagnostic's orthographic camera while
changing distances along the paper and the correct rectification. Arc-length
integration supplies the intrinsic mapping for diagnostic scoring. The synthetic
source frame is 1920 by 1080 pixels; the material scoring lattice is 177 by 121.

Each candidate fits nonnegative powers for three distant lights and an isotropic
environment. A second fit also searches uniform paper reflectance over a declared
finite grid. The ground-truth reflectance is included in that grid. These analytic
scene parameters are diagnostic inputs. An eventual scanner would have to infer
geometry, camera parameters and lighting from its single RGB input.

## Results

The refined study uses 1,024 facets. The table reports the change from the
reference page's correct intrinsic mapping and the best radiometric fit after
profiling lighting and reflectance.

| Height scale | Mapping difference p95, synthetic source pixels | Maximum radiance residual, linear eight-bit code units |
| --- | ---: | ---: |
| 0.8 | 7.426 | 0.531 |
| 1.0, reference | 0.000 | below 1e-10 |
| 1.2 | 7.963 | 0.487 |
| 1.5 | 20.220 | 1.160 |

At height scale 1.2, the candidate differs by 7.963 synthetic source pixels at p95
while fitting every sampled radiance channel within 0.487 linear eight-bit code
units. After linear eight-bit quantization, 83.53% of facet-channel values match
the reference. Even with reflectance fixed to its true value, the maximum residual
for that geometry is 0.694 code units.

The 256-facet study gives the same mapping difference and a maximum radiance
residual of 0.398 code units at height scale 1.2. The two resolutions both show weak
radiometric sensitivity in this example. They do not establish numerical
convergence of the renderer. The correct-geometry control fits at approximately
4.46e-16 RMSE in linear radiance on the refined mesh.

This result limits the use of a radiance-only reconstruction loss for selecting
subpixel geometry. A proposed learned inverse-rendering system would need
additional geometric evidence or supervised priors. No RGB encoder has been
trained for this branch. A training experiment must use only the checked Doc3D and
UVDoc corpus, with no imported shape, lighting or feature-model weights.

## Scope and reproduction

The experiment assumes ideal linear radiance, uniform reflectance, known
visibility and an analytic camera. It omits ink, sensor noise, camera response and
lens effects. The eight-bit comparison uses linear quantization, not an sRGB
camera model. Candidate mapping differences in this synthetic frame must not be
reported as native scanner errors.

Run the two studies into fresh output directories:

```sh
python -m oneshotscan.evaluation.radiance_identifiability \
  --device cuda --columns 17 --rows 9 --output artifacts/radiance-coarse
python -m oneshotscan.evaluation.radiance_identifiability \
  --device cuda --columns 33 --rows 17 --output artifacts/radiance-refined
```

The accompanying reports retain all ten candidate height scales, known-reflectance
controls, fitted light powers and source hashes:

- [256-facet report](radiative-inverse-graphics-results/coarse.json)
- [1,024-facet report](radiative-inverse-graphics-results/refined.json)
- [Study receipt](radiative-inverse-graphics-results/study-receipt.json)

Tests passed on CPU (37 passed, two CUDA skips) and an RTX 3070 (39 passed). These
counts cover the new radiometry and identifiability tests.

## Research context

[Outdoor inverse rendering from a single image using multiview self-supervision](https://arxiv.org/abs/2102.06591)
jointly estimates shape, reflectance and lighting. Its training uses multiview
stereo and illumination variation; those additional training collections and its
learned priors are outside this project's permitted corpus. This diagnostic uses
an explicitly defined synthetic scene and a numerical radiative-transfer model.

[Reflections on the Generalized Bas-Relief Ambiguity](https://vision.ucsd.edu/publications/2005/reflections-generalized-bas-relief-ambiguity)
studies the role of interreflection in shape ambiguity. The experiment above makes
no general claim that one RGB photograph uniquely determines a page's shape.
