# Phantoms

A phantom holds three things:

- a 3-D array of material **labels**, `phantom.phantom`, indexed `[z, y, x]`
- a list of **materials**, `phantom.phan_map`, where label `i` uses `phan_map[i]`
- the scanner **geometry**, `phantom.geomet`

## Built-in phantoms

| Class | Description | Size (z × y × x) |
|---|---|---|
| `fc.Catphan_404()` | Catphan CTP404 sensitometry module (high resolution, 200 mm field of view). `hi_res=False` loads a 512 × 512 version. | 10 × 1024 × 1024 |
| `fc.Catphan_515()` | Catphan CTP515 low-contrast module, with `analyse_515()` to measure insert contrast and CNR | 10 × 512 × 512 |
| `fc.Catphan_MTF()` | Catphan line-pair (resolution) module, with `analyse_515()` to estimate the MTF | 10 × 1024 × 1024 |
| `fc.Catphan_projections()` | Catphan for projection imaging, with a 512 × 512 detector | 512 × 512 × 15 |
| `fc.Catphan_404_Devon(atomic_number=26)` | CTP404 in a tabletop CZT geometry (322 mm source-to-axis), with metal inserts of the given element | 10 × 512 × 512 |

The classes `XCAT`, `XCAT2`, `XCAT_mandible` and `Anthropomorphic_Breast` need large phantom files (`ct_scan_*.npy`, `breast_phantom_*.npy`) that are not included in the repository.

## Materials

Change a material by editing `phan_map`:

```python
phantom = fc.Catphan_404()
print(phantom.phan_map)
phantom.phan_map[6] = "G4_BONE_CORTICAL_ICRP"
```

Names are files in `fastcat/data/mu`: Geant4/NIST materials, tissues, and elements by atomic number (as a string, for example `"13"`). See the [data catalog](../reference/data.md#materials) or call `fc.list_materials()`.

Label 0 is not attenuating, so voxels outside the object behave like vacuum.

Check the density of a material before you use it. For example, `G4_LUNG_ICRP` is lung *tissue* (about 1.05 g/cm³, close to water), while `G4_LUNG_LD_ICRP` is inflated lung. Comparing `fc.get_mu(name)(60)` values is a quick check.

**Mixed voxels.** If `phantom.is_non_integer = True`, fractional labels mix two neighbouring materials linearly. A label of 2.3 means 70 % of `phan_map[2]` and 30 % of `phan_map[3]`. This is useful for smooth boundaries.

## Geometry

`phantom.geomet` follows [TIGRE's](https://github.com/CERN/TIGRE) conventions. Lengths are in mm. Image quantities are ordered (z, y, x) and detector quantities (rows, columns).

| Attribute | Meaning |
|---|---|
| `DSO` | Source to rotation axis distance |
| `DSD` | Source to detector distance |
| `nDetector`, `dDetector`, `sDetector` | Number of detector pixels, pixel size, total size |
| `nVoxel`, `dVoxel`, `sVoxel` | Number of voxels, voxel size, total image size |
| `offOrigin`, `offDetector` | Offsets of the image and of the detector |
| `accuracy` | Ray sampling step in voxels (default 0.5) |

After changing a size, keep the derived values consistent:

```python
geo = phantom.geomet
geo.dVoxel = geo.sVoxel / geo.nVoxel
geo.sDetector = geo.nDetector * geo.dDetector
```

## Your own phantom from a NumPy array

```python
import numpy as np
import fastcat as fc

labels = np.zeros((16, 256, 256), dtype=np.int8)
# ... fill labels with 1, 2, 3 ...

phantom = fc.Phantom()
phantom.phantom = labels
phantom.phan_map = ["air", "water", "G4_BONE_CORTICAL_ICRP", "G4_LUNG_ICRP"]
phantom.is_non_integer = False

geo = fc.geometry_default(nVoxel=labels.shape)
geo.DSD, geo.DSO = 1500, 1000
geo.sVoxel = np.array([32.0, 200.0, 200.0])        # mm
geo.dVoxel = geo.sVoxel / geo.nVoxel
geo.nDetector = np.array([32, 512])
geo.dDetector = np.array([0.784, 0.784])
geo.sDetector = geo.nDetector * geo.dDetector
phantom.geomet = geo
```

The [custom phantom example](../examples/custom-phantom.md) builds a complete phantom and simulates it.

## Phantoms from CT scans (DICOM)

A patient or phantom CT can be simulated directly. fastcat reads the DICOM series, converts each voxel's Hounsfield units (HU) to a material and a density, and places the CT at the scanner's isocentre. Reading DICOM needs pydicom (`pip install -e ".[dicom]"`).

```python
import fastcat as fc

hu, spacing = fc.read_dicom("path/to/ct_series/", max_size=256)   # HU [z, y, x], mm
phantom = fc.CTPhantom(hu, spacing, n_rows=64)
phantom.return_projs(det, s, angles, mgy=0.05)
```

`read_dicom` accepts a folder (searched recursively), a file or a list of files. It sorts the slices along the patient axis and applies each slice's rescale slope and intercept. `max_size=256` averages a 512 × 512 CT down to 256 × 256, which is four times faster to simulate. `fc.CTPhantom.from_dicom(folder)` does both steps.

### Hounsfield units to materials: the Schneider method

`CTPhantom` uses the method of [Schneider et al. (2000)](https://doi.org/10.1088/0031-9155/45/2/314), with TOPAS's parameter table (`fastcat/data/ct/schneider_topas.txt`):

- **Density.** A piecewise-linear calibration gives the mass density of each voxel from its HU. HU 0 gives 1.018 g/cm³ and HU 1000 gives 1.61 g/cm³.
- **Material.** The HU range is split into 25 bins, from air and lung through adipose and soft tissues to bone with increasing calcium content, plus titanium for metal above 2995 HU. Each bin has an elemental composition of 13 elements.
- **Attenuation.** Each material's mass attenuation coefficient μ/ρ(E) comes from its elements (mixture rule). A voxel's attenuation is μ/ρ(E) of its material times its density.

The first bin (below −950 HU, air) is not attenuating.

```{note}
The TOPAS table also has a `DensityCorrection` factor for each HU. It is a correction for proton stopping powers (Geant4 against the XiO planning system), not a physical density, and changes soft-tissue densities by 3–5 %. fastcat ignores it by default. Use `fc.SchneiderConversion(density_correction=True)` to apply it, as TOPAS does.
```

### Your own calibration

Every CT scanner has its own HU calibration. To use yours, keep Schneider's materials and replace the density curve with points measured on your scanner (HU, mass density in g/cm³):

```python
conversion = fc.SchneiderConversion().with_density_curve(
    [-1000, -800, 0, 300, 1200, 3000],
    [0.001, 0.20, 1.00, 1.15, 1.70, 2.80],
)
phantom = fc.CTPhantom(hu, spacing, conversion=conversion)
```

A different parameter table in TOPAS format can be read with `fc.SchneiderConversion(table="my_table.txt")`.

### Geometry and limits

- The CT's slices are perpendicular to the rotation axis, and the image is centred on the isocentre. Crop or pad the HU array to choose what is scanned.
- By default, `CTPhantom` sets the number of detector columns so that the whole object (HU above −500) is in the field of view.
- The scatter model is fastcat's precomputed scatter for a 10 cm water-equivalent object, so scatter is only approximate for patients.

## Phantoms from `.mhd` files

`fc.get_phantom_from_mhd` reads a label image in MetaImage format, as used by GATE. It needs SimpleITK (`pip install -e ".[mhd]"`).

```python
phantom = fc.get_phantom_from_mhd("phantom.mhd", "range.txt",
                                  material_file="GateMaterials.db")
```

- **Range file:** each line with three entries, `low high material`, defines one material. Voxel value `i` uses the material on the `i`-th such line, counting from zero, so the first line (value 0) is not attenuating.
- **Material file (optional):** a GATE material database. fastcat computes attenuation coefficients for its materials from their elemental composition and density, and saves them in `fastcat/data/mu`.

The geometry defaults to 1510 mm source-to-detector distance and a 512 × 512 detector of 0.784 mm pixels; change `phantom.geomet` as needed.
