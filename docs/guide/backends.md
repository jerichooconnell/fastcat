# CPU and GPU backends

Ray tracing and reconstruction run on one of two backends:

| Backend | Requires | Speed |
|---|---|---|
| `"tigre"` | An NVIDIA GPU, CUDA and [TIGRE](https://github.com/CERN/TIGRE) | Fastest |
| `"cpu"` | Nothing extra (numba makes it fast) | Slower, but works everywhere |

By default (`"auto"`) fastcat uses TIGRE when it can be imported and runs, and the CPU otherwise. If a TIGRE call fails, for example because there is no GPU, fastcat logs a warning and uses the CPU for the rest of the session.

## Choosing a backend

```python
import fastcat as fc

fc.get_backend()        # what the next simulation will use: 'tigre' or 'cpu'
fc.set_backend("cpu")   # always use the CPU
fc.set_backend("gpu")   # always use TIGRE; error if it is not available
fc.set_backend("auto")  # the default
```

The `FASTCAT_BACKEND` environment variable does the same (`cpu`, `gpu` or `auto`). It is read when fastcat is imported.

## Do the backends agree?

Yes, to within interpolation round-off. The CPU backend follows TIGRE's geometry conventions and re-implements its interpolated ray-marching projector, its FDK filters and weights, and CGLS. The test suite checks the CPU backend against analytic line integrals, and checks full simulations against Monte Carlo data and TrueBeam measurements.

## Performance tips

The CPU backend is compiled with [numba](https://numba.pydata.org) and uses every core. The first call compiles the kernels, which takes a few seconds; the result is cached for later sessions. Without numba, fastcat falls back to a much slower pure NumPy implementation.

On an 8-core laptop, the [quickstart](../quickstart.md) simulation (1024 × 1024 Catphan, 180 projections, 10 energies) takes about 12 minutes, almost all of it ray tracing. To make it faster:

- **Sample rays less densely.** `phantom.geomet.accuracy = 1.0` samples each ray once per voxel instead of twice. In our test this made ray tracing about 35 % faster and changed the projections by at most 0.02 %.
- **Use fewer angles.** Time is proportional to the number of projections.
- **Use a smaller phantom.** For example, `fc.Catphan_404(hi_res=False)` is 512 × 512 instead of 1024 × 1024.
- **Reuse ray tracing** when you change only the dose, detector, scatter or filters: see [reusing the ray tracing](simulation.md#reusing-the-ray-tracing).

| Environment variable | Effect |
|---|---|
| `FASTCAT_BACKEND` | `cpu`, `gpu` or `auto` |
| `FASTCAT_NUMBA=0` | Use the pure NumPy fallback, even if numba is installed |
| `NUMBA_NUM_THREADS` | Number of CPU threads |

## Low-level functions

`fastcat.projectors` exposes the operations directly. They accept a fastcat or TIGRE geometry:

| Function | Equivalent in TIGRE |
|---|---|
| `forward_project(img, geo, angles)` | `tigre.Ax` |
| `backproject(proj, geo, angles, weighting)` | `tigre.Atb` |
| `fdk(proj, geo, angles, filter)` | `tigre.algorithms.fdk` |
| `cgls(proj, geo, angles, niter)` | `tigre.algorithms.cgls` |
| `geometry_default(nVoxel=...)` | `tigre.geometry_default` |

Each takes an optional `backend=` argument to override the global choice for one call.

## Geometry conventions

These are the same as TIGRE's Python interface:

- Images are indexed `img[z, y, x]`; projections `proj[angle, v, u]`.
- At angle 0 the source is at (+DSO, 0, 0) and the detector plane at x = −(DSD − DSO). The source and detector rotate counter-clockwise about the z axis.
- Detector column u increases along +y (before rotation). Detector row v = 0 is at the top (+z).
- Lengths are in mm, and line integrals are in mm × (image units).

The CPU backend supports cone-beam geometry with rotation about z, plus image and detector offsets and a centre-of-rotation offset. It does not support detector tilts (`rotDetector`) or the second and third Euler angles; those need TIGRE.
