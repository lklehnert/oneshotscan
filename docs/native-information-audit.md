# Native training inputs and background policy

The shared training manifest contains three Doc3D captures whose recorded
black-background fraction is at least 0.5. One is also in the legacy eight-capture
fixture used by the meta-adaptation pilot. That fixture and the shared full
corpus therefore fail the new strict background check.

The [input audit](data/native-information-v1/input-audit.json) records these
findings and selects eight verified native-resolution training inputs for
subsequent information-retention experiments. It performs no model training.

## Background-policy correction

The new training guard requires each selected Doc3D entry to have a finite
recorded black-background fraction below 0.5. Missing or malformed metadata
also fails the check. The shared manifest validator still checks capture,
geometry and texture-family leakage before this policy is applied.

| Doc3D capture | Recorded black-background fraction |
| --- | ---: |
| `doc3d-9_8-vc_Page_039-jJr0001` | 0.626786100 |
| `doc3d-hf1-1_887_4-tc_Page_380-Xsv0001` | 0.540570399 |
| `doc3d-hf1-1_922_7-pp_Page_222-i450001` | 0.522104312 |

The original 2,111-capture training corpus contains 1,337 Doc3D and 774 UVDoc
captures. Applying the new guard leaves 1,334 Doc3D and 774 UVDoc captures,
2,108 in total. These exclusions are explicit in the audit. The original
manifest and all split assignments remain unchanged, including the fixed 126
validation captures.

This is an audit of existing manifest metadata; it did not remeasure background
pixels. It does not establish how the three entries affected mapping accuracy.
Completed experiments documented as using the whole 2,111-capture corpus inherit
this input-policy limitation. Their historical measurements and artifacts are
preserved.

The [meta-adaptation pilot](meta-adaptation-experiment.md) used the legacy
Doc3D capture with fraction 0.626786100. Its failed training diagnostics do not
satisfy the current background requirement. The maintained meta trainer now
rejects a blocked selection before constructing a learner or creating an
experiment output directory. The original models and reports remain available
as historical evidence from commit `381d253`.

## Verified native inputs

The audit selects four eligible Doc3D captures matched to the expanded raw-source
index and four UVDoc training captures. It verifies each raw image hash, native
image dimensions, prepared geometry hash and selected training texture hash.
The Doc3D entries have recorded black-background fractions below 0.5.

| Source | Selected training captures | Native image dimensions |
| --- | ---: | --- |
| Expanded Doc3D | 4 | 448 × 448 pixels |
| UVDoc | 4 | 1920 × 1080 pixels |

Increasing the size of a 448-pixel Doc3D image cannot add native detail. UVDoc's
native photographs contain more pixels than the existing 640-pixel prepared
images. The audit reads image headers and checks source bytes; it does not
replace native RGB with an upsampled cache. The report lists the exact capture
and texture identities.

## Annotation-only interpolation check

The audit also measures the error introduced by a 33-by-33 mapping grid. It
samples each annotated native-coordinate map onto that grid, interpolates it
back to a 177-by-121 scoring lattice and compares it with the annotated map.
The errors pool all eight selected training captures at their listed native
resolutions.

| Quantity | Native source-photo pixels |
| --- | ---: |
| Median | 0.070243491 |
| p95 | 0.352943044 |
| Maximum | 8.038887724 |

These are representation errors with annotations supplying the map. They do
not measure an RGB learner, a complete scanner or performance on unseen data.
The audit checks units using a known pixel-center resize, verifies that
canonicalization only reorders the native XY values, and tests a pixel-extent
encode/decode round trip. It applies no normalization to the reported
pixel-coordinate differences.

## Information-retention question

The existing [Fourier operator](../src/oneshotscan/geometry/fourier_operator.py)
already uses pixel unshuffle, which rearranges image samples into channels.
Its next learned projection reduces 194 channels to 64. Thus, that operation
alone does not make the complete encoder invertible.

[i-RevNet](https://arxiv.org/html/1802.07088v1) demonstrates an encoder with an
explicit inverse using coefficient-preserving rearrangements and additive
coupling blocks. Its classification experiments do not establish document
geometry accuracy. A scanner experiment would still need to test whether
retaining native RGB coefficients improves mapping relative to a matched
lost-detail input control. The current audit supplies verified inputs and
checks an interpolation floor; it does not resolve that question.

## Implementation validation

Validation passed 2,857 CPU tests, with 95 skips and 94 warnings, and 82 CUDA
family tests. The formatter left all seven changed Python files unchanged.
The [validation receipt](data/native-information-v1/implementation-validation.json)
and adjacent logs record the runs and source hashes. The
[evidence-integrity receipt](data/native-information-v1/final-evidence-integrity.json)
checks the copied evidence, source hashes, audit values and 121 local links;
it also verifies that the revised documents retain their previous link
destinations.

The maintained audit is
[`evaluation/native_information_audit.py`](../src/oneshotscan/evaluation/native_information_audit.py).
The strict selection check is in
[`data/training_policy.py`](../src/oneshotscan/data/training_policy.py).
The [results index](native-information-results.json) records the portable reports
and their checksums.
