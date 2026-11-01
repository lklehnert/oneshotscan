# Chart orientation and boundary-load equilibrium

An audit of 2,237 prepared Doc3D and UVDoc captures found no evidence that the canonical page-corner rule explains the current native-photo mapping errors. A separate mechanics experiment tests a geometry decoder that would obtain a deformed sheet by solving elastic equilibrium under boundary loads. No RGB predictor has been trained for this decoder.

## Canonical chart orientation

A chart specifies the row and column ordering of the page's material-coordinate grid. The current target convention places the corner with the smallest image-space x+y at the start of that grid. This selection can jump when the camera view rotates past a corner-score tie. Such a jump could make a continuous regression target difficult to learn.

The audit verified every prepared sample hash and tested all four quarter-turns of each capture, giving 8,948 states. None was within 10 degrees of an active corner-selection switch. The minimum distance was 12.4705 degrees for Doc3D training captures, 30.5885 degrees for UVDoc training captures and 30.3827 degrees for UVDoc development captures. Native rectangular frames and square prepared frames selected the same corner in every tested state.

On the fixed 126-capture native protocol, the Spearman correlation between switch distance and per-capture median mapping error was -0.0319 for the categorical scanner and -0.0561 for the paired-appearance scanner. These measurements do not support prioritizing chart-orbit supervision for this corpus. They cover the prepared captures and quarter-turns; they do not test every synthetic homography used in earlier training.

The audit is implemented in `src/oneshotscan/evaluation/chart_gauge_audit.py`. It changes neither scanner inference nor the existing accuracy reports. The primary paper [Equivariant Frames and the Impossibility of Continuous Canonicalization](https://arxiv.org/html/2402.16077v1) establishes limitations for particular symmetry-equivariant constructions. It does not establish that those limitations cause this scanner's errors.

## A decoder based on elastic equilibrium

The proposed RGB system would predict boundary-load controls and camera parameters. A numerical solver would then deform an initially flat rectangular sheet. This differs from the completed camera-sheet model's direct vertex predictions, the crease program's explicit fold sequence and the heuristic mesh's direct optimization of vertex positions: the proposed decoder requires its interior vertices to satisfy a specified force balance.

The prototype uses a St Venant–Kirchhoff membrane energy and a bending energy based on differences between neighboring triangle normals. The material width is normalized to one. Its model excludes permanent creases, interior contacts and spatially varying body loads. These assumptions restrict which captured pages it may represent.

The first capacity control uses four Doc3D and four UVDoc training captures. It starts from the annotated 3D surface, fits the camera from annotations and holds annotated boundary vertices fixed. A two-ring control also fixes a narrow band next to the boundary. These favorable inputs are prohibited at scanner inference and serve only to test the decoder.

Each capture is tested with three dimensionless bending ratios, two clamp widths and two body-force choices. The force choices are zero and a uniform vector fitted to the initial interior force residual. That fitted vector stays fixed during relaxation. It is not a search over every possible loading condition.

With a 33×25 mesh and 150 optimizer iterations, the unrelaxed annotation-based interpolation scored 0.1219 px median and 0.6164 px p95 across these eight training captures. The arm with the lowest pooled p95 after relaxation scored 1.0999 / 4.5067 px. These are native source-photo units pooled across the selected training captures, whose image dimensions differ. None of the 96 relaxations met the declared maximum nodal force-residual tolerance of 1e-8; all reached the iteration limit. The result therefore leaves numerical convergence unresolved and does not establish a global representation-error floor.

Two completed follow-ups increased the iteration limit to 1,500 and tested a finer mesh. The table reports pooled native-photo errors on the same eight training captures. For each run, the selected relaxed arm is the single arm with the lowest pooled p95 across those captures.

| Mesh | Iteration limit | Unrelaxed median / p95 (px) | Selected relaxed median / p95 (px) | Relaxations meeting force tolerance |
| --- | ---: | ---: | ---: | ---: |
| 33×25 | 150 | 0.1219 / 0.6164 | 1.0999 / 4.5067 | 0 of 96 |
| 33×25 | 1,500 | 0.1219 / 0.6164 | 1.2469 / 5.2219 | 3 of 96 |
| 65×49 | 1,500 | 0.0607 / 0.3369 | 1.4128 / 5.5059 | 0 of 96 |

All three runs selected the two-ring, zero-body-force arm with bending ratio 1e-8. The finer mesh reduced the annotation interpolation error before relaxation. Neither follow-up improved the selected arm's relaxed error. Only three longer-run relaxations met the force-residual tolerance, so convergence remains unresolved for most cases. The two-ring clamp also covers a narrower material band on the finer mesh, which limits a direct mesh-resolution comparison. These local solves under restricted loading assumptions do not establish a global representation-error floor. An RGB boundary-load predictor has not been trained.

Saved-archive verification replayed all 21,417 scoring sites for each capture and arm, including unsupported-site penalties. It checked archive hashes, exact boundary clamps, nondegenerate triangles and nonincreasing solver objectives for all 288 relaxed geometries across the three runs. The software passed 2,566 CPU/export tests, with 89 skips, and 42 focused tests in the GPU environment. The machine-readable [results and provenance](chart-gauge-and-equilibrium-results.json) retain every arm and the validation receipts.

The solver is implemented in `src/oneshotscan/geometry/clamped_shell.py`, and the experiment is in `src/oneshotscan/evaluation/clamped_shell_control.py`. It has no learned weights. The test produces geometry diagnostics without running a complete scanner or correcting illumination. The source-pixel resampling and illumination stages of completed scanners are unchanged.

[Differentiable Cloth Simulation for Inverse Problems](https://papers.nips.cc/paper_files/paper/2019/hash/28f0b864598a1291557bed248a998d4e-Abstract.html) demonstrates simulator differentiation for inverse problems, including parameter estimation and motion control. [Physically Compatible 3D Object Modeling from a Single Image](https://arxiv.org/html/2405.20510v2) models rest shape, mechanical properties and external forces jointly. Neither source demonstrates this document scanner's required accuracy or identifies an unrestricted paper shape from one ordinary RGB photograph.
