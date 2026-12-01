# Reconstruction

```python
phantom.reconstruct("FDK", filt="hamming")
img = phantom.img          # shape (nz, ny, nx), μ in cm⁻¹
```

`reconstruct` uses the phantom's geometry and angles, so the image has the same grid as `phantom.phantom`.

## FDK

`"FDK"` is the Feldkamp–Davis–Kress filtered backprojection algorithm, the standard for CBCT. It is fast: about 10 seconds for the 1024 × 1024 Catphan on a laptop CPU. The `filt` argument chooses the ramp-filter window:

| `filt` | Character |
|---|---|
| `"ram_lak"` | Pure ramp: sharpest, noisiest |
| `"shepp_logan"` | Slight smoothing |
| `"cosine"` | Moderate smoothing |
| `"hamming"` (default) | Smoother, lower noise |
| `"hann"` | Smoothest |

FDK assumes the angles cover a full rotation evenly; it does not apply short-scan (Parker) weights.

### Slices must be inside the cone

FDK can only reconstruct voxels that project onto the detector. If you reduce the number of detector rows, check that the image slices lie inside the cone. Otherwise they reconstruct to zero. The Catphan phantoms use 16 mm slices, so their two central slices are centred at z = ±8 mm. That is fine with the default 64 rows, which cover about ±17 mm at the axis, but not with 16 rows (about ±4 mm). In that case, reconstruct on a thinner grid; see [reconstructing other projections](#reconstructing-other-projections).

## CGLS

```python
phantom.reconstruct("CGLS", niter=20)
```

Conjugate gradient least squares is an iterative method. Each iteration costs one forward projection and one backprojection, so it is much slower than FDK, especially on the CPU. On the CPU, fastcat restarts CGLS if the residual starts to grow, the same strategy TIGRE uses, and stops if a restart does not help.

## Reconstructing other projections

The reconstruction functions work on any projections and geometry:

```python
from fastcat import projectors

img = projectors.fdk(proj, geo, angles, filter="ram_lak")
img = projectors.cgls(proj, geo, angles, niter=20)
```

`proj` has shape `(n_angles, nDetector[0], nDetector[1])`. `geo` is a geometry from `fc.geometry_default` (or TIGRE), and `angles` is in radians. See [CPU and GPU backends](backends.md) for the conventions.

To reconstruct a simulation on a different image grid, copy its geometry and change only the image part. For example, eight 1 mm slices around the centre:

```python
import numpy as np

geo = phantom.geomet.copy()
geo.nVoxel = np.array([8, geo.nVoxel[1], geo.nVoxel[2]])
geo.sVoxel = np.array([8.0, geo.sVoxel[1], geo.sVoxel[2]])
geo.dVoxel = geo.sVoxel / geo.nVoxel
img = projectors.fdk(phantom.proj, geo, phantom.angles, filter="hamming")
```
