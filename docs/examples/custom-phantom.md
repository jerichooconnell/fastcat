# Build your own phantom

Make a phantom from a NumPy array of material labels: a 180 mm water cylinder with cortical bone, inflated lung and adipose rods, and a 4 mm aluminium rod in the centre. Then simulate a 100 kVp scan and compare FDK with 10 iterations of CGLS. Script: {download}`05_custom_phantom.py`.

The steps are:

1. Fill an integer array, indexed `[z, y, x]`, with labels. Label 0 is not attenuating.
2. Create `fc.Phantom()`, and set `phantom.phantom`, `phantom.phan_map` (label `i` uses material `phan_map[i]`) and `phantom.is_non_integer = False`.
3. Make a geometry with `fc.geometry_default(nVoxel=labels.shape)`, then set the distances, voxel size and detector.

```{figure} figures/custom_mu.png
:alt: Attenuation coefficients of the phantom materials
:width: 80%
Attenuation coefficients of the materials, from `fc.get_mu(name)`. Element names are atomic numbers: `"13"` is aluminium.
```

```{figure} figures/custom_reconstruction.png
:alt: Label map, FDK and CGLS reconstructions of the custom phantom
The label map, the FDK reconstruction, and 10 iterations of CGLS.
```

```{literalinclude} 05_custom_phantom.py
:language: python
```
