# Simulate a CT scan

Read a CT series from DICOM files, convert its Hounsfield units to materials and densities with the Schneider method, and simulate a kV CBCT scan of it. Script: {download}`07_ct_phantom.py`.

```bash
python docs/examples/07_ct_phantom.py figures/ path/to/your/dicom/folder
```

Without a DICOM folder the script writes a synthetic head CT (skull, brain, ventricles and a frontal sinus) and uses that, so it runs anywhere. It needs pydicom.

```{figure} figures/ct_conversion.png
:alt: CT slice, Schneider material map and density map of the synthetic head
The CT slice, the Schneider material of each voxel (1 to 25), and the mass density from the HU calibration.
```

```{figure} figures/ct_reconstruction.png
:alt: Projection and FDK reconstruction of the synthetic head
A projection and the FDK reconstruction, 180 projections at 0.05 mGy each, with fastcat's scatter model. The darker centre of the brain is cupping from scatter and beam hardening.
```

On an 8-core laptop CPU the simulation (24 slices of 256 × 256, 64 × 384 detector, 180 projections) took about 4 minutes.

```{literalinclude} 07_ct_phantom.py
:language: python
```
