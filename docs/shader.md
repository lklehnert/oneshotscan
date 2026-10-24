# Bilinear-grid shader sketch

`shaders/bilinear_grid.frag` targets GLSL ES 3.20 and evaluates a material-grid
backward map directly. It samples registered original RGB with `textureGrad`.
This is an integration sketch, not a tested Android renderer. It does not run
the detector, fit geometry, triangulate depth, decode indices, or flatten a mesh.

## Host contract

Upload the fitted, validated grid rather than a dense full-resolution map:

| Uniform | Required storage and meaning |
| --- | --- |
| `uSource` | Original RGB texture, with source row 0 uploaded as texture row 0 |
| `uGridPositions` | `(cols, rows)` RG32F texture, `(x, y)` source pixel centers |
| `uCellValidity` | `(cols - 1, rows - 1)` texture, red channel 1 for valid cells |
| `uOutputSize` | Integer output `(width, height)`, each dimension at least 2 |

Nominal row/column order must match the CPU `GridSpec`. Integer `texelFetch`
access avoids grid interpolation by the sampler. Source coordinate `(0, 0)`
means the center of the first uploaded pixel. Do not introduce a second texture
flip in an Android camera/image loader without adapting this contract.

Render a fullscreen primitive over a viewport exactly `uOutputSize`, at viewport
origin `(0, 0)`. Output page row zero is at the top of the framebuffer. OpenGL
readback is bottom-row first; a host readback or display transform must respect
that distinction. The fragment shader converts bottom-up `gl_FragCoord` to
page coordinates before computing grid fractions.

Supply only cells that have passed index, fit, local-fold, and overlap checks on
the CPU. A coarse cell mask cannot express every pixel-level failure of a more
general map. TPS, projective cell maps, and irregular intrinsically flattened
projector meshes need their own sampling representation; this shader does not
implement them.

## Filtering and invalid output

The shader derives source-pixel gradients analytically from each bilinear cell
and scales them by output pixel spacing. `textureGrad` uses those gradients for
texture level/filter selection. The host must configure source filtering and
provide mipmaps where needed. Hardware anisotropic filtering requires supported
sampler/extension settings; `textureGrad` alone does not guarantee anisotropic
filtering on every device. CPU anisotropic filtering is a separate bounded
reference implementation.

An invalid cell, nonfinite source coordinate, or out-of-image coordinate produces
white RGB with alpha zero. Valid samples have alpha one. Preserve this validity
information instead of silently treating filled pixels as observed content.
Color space, camera transfer functions, mipmap generation, blending, and output
encoding belong to the host integration and have not been qualified here.

## Validation performed

The shader was formatted with `clang-format` and passed:

```bash
glslangValidator -S frag shaders/bilinear_grid.frag
```

This is a syntax/compiler check. There has been no GPU image-parity test,
OpenGL ES driver test, Android timing, or mobile memory measurement.
