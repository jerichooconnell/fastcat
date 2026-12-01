#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
CT images as fastcat phantoms.

A CT image in Hounsfield units (HU) is converted to materials and densities
with the method of Schneider et al. (2000):

* each voxel's **mass density** comes from a piecewise-linear calibration
  of HU against density, and
* each voxel's **material** is one of 25 tissues (air, lung, adipose, soft
  tissues, bone of increasing mineral content, and titanium), chosen by HU
  range, with an elemental composition from Schneider et al.

The attenuation coefficient of a voxel at energy E is then
``mu(E) = (mu/rho)_material(E) * density``, where the mass attenuation
coefficient of each material comes from its elements (mixture rule).

The default parameters are TOPAS's ``HUtoMaterialSchneider`` table
(``fastcat/data/ct/schneider_topas.txt``). Use ``SchneiderConversion`` to
read another table in the same format, or ``with_density_curve`` to use
your own scanner's HU-to-density calibration.

Reference: Schneider W, Bortfeld T, Schlegel W. Correlation between CT
numbers and tissue parameters needed for Monte Carlo simulations of
clinical dose distributions. Phys Med Biol 2000;45:459-478.
"""

import functools
import logging
import os

import numpy as np

from fastcat.projectors import geometry_default
from fastcat.simulate import Phantom, data_path
from fastcat.spectrum import log_interp_1d

logger = logging.getLogger(__name__)

__all__ = ["SchneiderConversion", "CTPhantom", "read_dicom"]

DEFAULT_TABLE = os.path.join(data_path, "ct", "schneider_topas.txt")

# Element names used in Schneider tables -> atomic number
_ELEMENTS = {
    "hydrogen": 1, "carbon": 6, "nitrogen": 7, "oxygen": 8, "sodium": 11,
    "magnesium": 12, "phosphorus": 15, "phosphor": 15, "sulfur": 16,
    "sulphur": 16, "chlorine": 17, "argon": 18, "potassium": 19,
    "calcium": 20, "titanium": 22, "iron": 26, "iodine": 53,
}


def _parse_topas(path):
    """Read the numeric and string vectors of a TOPAS parameter file."""
    params = {}
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line or "=" not in line or ":" not in line.split("=", 1)[0]:
                continue
            key, value = line.split("=", 1)
            kind, name = key.strip().split(":", 1)
            name = name.strip().split("/")[-1]
            tokens = value.split()
            count = int(tokens[0])
            items = tokens[1:1 + count]
            if len(items) != count:
                raise ValueError(f"{name}: expected {count} values, found {len(items)}")
            if kind.strip() == "sv":
                params[name] = [t.strip('"') for t in items]
            else:
                params[name] = [float(t) for t in items]
    return params


@functools.lru_cache(maxsize=None)
def _element_densities():
    from fastcat.utils import get_element_density

    return np.asarray(get_element_density(), dtype=float)


@functools.lru_cache(maxsize=None)
def _element_mu_over_rho(z):
    """Energies (keV) and mass attenuation coefficient (cm^2/g) of element z."""
    table = np.loadtxt(os.path.join(data_path, "mu", f"{z}.csv"), delimiter=",")
    return table[0], table[1] / _element_densities()[z - 1]


class SchneiderConversion:
    """
    Hounsfield units to mass density and material (Schneider et al. 2000).

    Parameters
    ----------
    table : str, optional
        TOPAS-format parameter file. Defaults to the table shipped with
        fastcat (``fastcat/data/ct/schneider_topas.txt``).
    density_correction : bool, optional
        Multiply the density by the table's ``DensityCorrection`` factors.
        These are a proton stopping-power correction (Geant4 against the
        XiO planning system), not a physical density, so they are off by
        default; set True to reproduce TOPAS (and fastcat's
        ``ggems_scatter`` branch).
    """

    def __init__(self, table=None, density_correction=False):
        self.table = table or DEFAULT_TABLE
        p = _parse_topas(self.table)
        self.hu_sections = np.array(p["SchneiderHounsfieldUnitSections"], dtype=float)
        self.density_offset = np.array(p["SchneiderDensityOffset"])
        self.density_factor = np.array(p["SchneiderDensityFactor"])
        self.density_factor_offset = np.array(p["SchneiderDensityFactorOffset"])
        self.elements = list(p["SchneiderElements"])
        self.material_sections = np.array(p["SchneiderHUToMaterialSections"], dtype=float)
        n_materials = len(self.material_sections) - 1
        self.weights = np.array([p[f"SchneiderMaterialsWeight{i + 1}"] for i in range(n_materials)])
        self.hu_min = int(self.hu_sections[0])
        self.hu_max = int(self.hu_sections[-1]) - 1

        hu = np.arange(self.hu_min, self.hu_max + 1, dtype=float)
        section = np.clip(np.searchsorted(self.hu_sections, hu, side="right") - 1,
                          0, len(self.density_offset) - 1)
        density = self.density_offset[section] + self.density_factor[section] * (
            self.density_factor_offset[section] + hu)
        self.density_correction = bool(density_correction)
        if density_correction:
            density = density * np.array(p["DensityCorrection"])[: len(hu)]
        self._density_lut = density
        self._mu_cache = {}

    # --- Material names ----------------------------------------------------
    @property
    def n_materials(self):
        return len(self.weights)

    @property
    def material_names(self):
        """One name per material, e.g. ``"Schneider07 (HU 7 to 18)"``."""
        s = self.material_sections
        return [f"Schneider{i + 1:02d} (HU {int(s[i])} to {int(s[i + 1])})"
                for i in range(self.n_materials)]

    # --- Conversions ----------------------------------------------------------
    def _hu_index(self, hu):
        return np.clip(np.rint(np.asarray(hu, dtype=float)), self.hu_min, self.hu_max).astype(np.int64)

    def density(self, hu):
        """Mass density (g/cm^3) for HU values (array-like)."""
        return self._density_lut[self._hu_index(hu) - self.hu_min]

    def material_index(self, hu):
        """Material number (0 to n_materials - 1) for HU values."""
        h = self._hu_index(hu)
        index = np.searchsorted(self.material_sections, h, side="right") - 1
        return np.clip(index, 0, self.n_materials - 1).astype(np.uint8)

    def mu_over_rho(self, i):
        """
        Mass attenuation coefficient (cm^2/g) of material ``i`` as a function
        of energy in keV, from its elemental composition (mixture rule).
        """
        if i not in self._mu_cache:
            parts = []
            for name, weight in zip(self.elements, self.weights[i]):
                if weight > 0:
                    z = _ELEMENTS[name.strip().lower()]
                    parts.append((weight,) + _element_mu_over_rho(z))
            energies = np.unique(np.concatenate([e for _, e, _ in parts]))
            total = np.zeros_like(energies)
            for weight, e, mu in parts:
                total += weight * log_interp_1d(e, mu)(energies)
            self._mu_cache[i] = log_interp_1d(energies, total)
        return self._mu_cache[i]

    def mu(self, hu, energy_keV):
        """Linear attenuation coefficient (1/cm) for HU values at one energy."""
        index = self.material_index(hu)
        table = np.array([self.mu_over_rho(i)(energy_keV) for i in range(self.n_materials)])
        return table[index] * self.density(hu)

    def with_density_curve(self, hu_points, density_points):
        """
        Copy of this conversion that uses your own HU-to-mass-density
        calibration (piecewise linear between the points, in g/cm^3) instead
        of Schneider's. The material assignment is unchanged.
        """
        other = SchneiderConversion.__new__(SchneiderConversion)
        other.__dict__.update(self.__dict__)
        other._mu_cache = self._mu_cache
        hu = np.arange(self.hu_min, self.hu_max + 1, dtype=float)
        other._density_lut = np.interp(hu, np.asarray(hu_points, float),
                                       np.asarray(density_points, float))
        other.density_correction = False
        return other


class CTPhantom(Phantom):
    """
    A phantom made from a CT image in Hounsfield units.

    Each voxel gets a material and a density from ``conversion``
    (Schneider's method by default). The CT's slices are perpendicular to
    the rotation axis, and the image is centred on the isocentre.

    Parameters
    ----------
    hu : ndarray
        CT image in HU, indexed ``[z, y, x]`` (slices, rows, columns).
    spacing : sequence of 3 floats
        Voxel size in mm, ``(dz, dy, dx)``.
    conversion : SchneiderConversion, optional
        HU to material and density conversion.
    n_rows : int, optional
        Detector rows (default 64).
    n_columns : int, optional
        Detector columns. By default, enough to cover the object (HU above
        -500) without truncation.
    pitch : float, optional
        Detector pixel size in mm (default 0.784).
    DSD, DSO : float, optional
        Source-detector and source-isocentre distances in mm.

    Attributes
    ----------
    phantom : ndarray of uint8
        Material number of each voxel. Material 0 (air) is not attenuating.
    density : ndarray of float32
        Mass density of each voxel (g/cm^3).
    mu_functions : list
        Mass attenuation coefficient of each material, used with
        ``density`` by :meth:`return_projs`.
    """

    def __init__(self, hu, spacing, conversion=None, n_rows=64, n_columns=None,
                 pitch=0.784, DSD=1500.0, DSO=1000.0):
        hu = np.asarray(hu)
        if hu.ndim != 3:
            raise ValueError("hu must be a 3-D array indexed [z, y, x]")
        spacing = np.asarray(spacing, dtype=float)
        conversion = conversion or SchneiderConversion()
        self.conversion = conversion
        self.phantom = conversion.material_index(hu)
        self.density = conversion.density(hu).astype(np.float32)
        self.phan_map = conversion.material_names
        self.mu_functions = [conversion.mu_over_rho(i) for i in range(conversion.n_materials)]
        self.is_non_integer = False

        geo = geometry_default(nVoxel=hu.shape)
        geo.DSD, geo.DSO = float(DSD), float(DSO)
        geo.sVoxel = spacing * np.array(hu.shape)
        geo.dVoxel = geo.sVoxel / geo.nVoxel
        if n_columns is None:
            n_columns = self.columns_to_cover(hu, spacing, DSD, DSO, pitch)
        geo.nDetector = np.array([int(n_rows), int(n_columns)])
        geo.dDetector = np.array([pitch, pitch])
        geo.sDetector = geo.nDetector * geo.dDetector
        self.geomet = geo

    @staticmethod
    def columns_to_cover(hu, spacing, DSD, DSO, pitch, threshold=-500):
        """Detector columns needed to see the whole object without truncation."""
        body = np.asarray(hu) > threshold
        if not body.any():
            return 256
        ny, nx = body.shape[1:]
        ys = (np.arange(ny) - (ny - 1) / 2) * spacing[1]
        xs = (np.arange(nx) - (nx - 1) / 2) * spacing[2]
        footprint = body.any(axis=0)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        radius = float(np.sqrt(yy[footprint] ** 2 + xx[footprint] ** 2).max())
        radius += max(spacing[1], spacing[2])
        if radius >= DSO:
            raise ValueError("The object is larger than the source-isocentre distance")
        half_width = radius * DSD / np.sqrt(DSO**2 - radius**2)
        return int(np.ceil(2 * half_width / pitch / 32.0) * 32)

    @classmethod
    def from_dicom(cls, path, **kwargs):
        """Read a DICOM CT series (see :func:`read_dicom`) and make a phantom."""
        hu, spacing = read_dicom(path)
        return cls(hu, spacing, **kwargs)


def _dicom_files(path):
    if isinstance(path, (list, tuple)):
        return [str(p) for p in path]
    if os.path.isdir(path):
        found = []
        for root, _, names in os.walk(path):
            for name in sorted(names):
                if name.upper() != "DICOMDIR":
                    found.append(os.path.join(root, name))
        return found
    return [str(path)]


def _block_mean(image, factor):
    if factor == 1:
        return image
    ny, nx = (image.shape[0] // factor) * factor, (image.shape[1] // factor) * factor
    return image[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3))


def read_dicom(path, max_size=None):
    """
    Read a CT series from DICOM files.

    Parameters
    ----------
    path : str or list of str
        A folder (searched recursively), one file, or a list of files. If
        the files hold several series, the one with the most slices is used.
    max_size : int, optional
        If given, average blocks of pixels so the slices are at most
        ``max_size`` pixels wide and high (for example 256 to speed up
        simulations of 512 x 512 CTs). The slices are read one at a time,
        so this also limits memory use.

    Returns
    -------
    hu : ndarray of float32
        The image in Hounsfield units, indexed ``[z, y, x]``, with slices
        sorted along the patient axis.
    spacing : ndarray
        Voxel size in mm, ``(dz, dy, dx)``.

    Needs pydicom (``pip install pydicom``). Only single-frame images are
    supported; compressed transfer syntaxes need pydicom's optional decoders.
    """
    try:
        import pydicom
    except ImportError as exc:
        raise ImportError("Reading DICOM needs pydicom: pip install pydicom") from exc

    # First pass: headers only, to find and sort the series
    series = {}
    for f in _dicom_files(path):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:  # not a DICOM file
            continue
        if "Rows" not in ds or "ImagePositionPatient" not in ds or "PixelSpacing" not in ds:
            continue
        if int(ds.get("NumberOfFrames", 1) or 1) > 1:
            raise NotImplementedError("Multi-frame (enhanced) CT images are not supported")
        series.setdefault(str(ds.get("SeriesInstanceUID", "")), []).append((f, ds))
    if not series:
        raise ValueError(f"No DICOM images found in {path}")
    slices = max(series.values(), key=len)
    if len(series) > 1:
        logger.warning(f"Found {len(series)} series; using the one with {len(slices)} slices")

    first = slices[0][1]
    orientation = np.array(first.get("ImageOrientationPatient", [1, 0, 0, 0, 1, 0]), float)
    normal = np.cross(orientation[:3], orientation[3:])
    if abs(abs(normal[2]) - 1) > 1e-3:
        logger.warning("The images are not axial; fastcat treats them as axial slices")

    def position(item):
        return float(np.dot(np.array(item[1].ImagePositionPatient, float), normal))

    slices.sort(key=position)
    factor = 1
    if max_size:
        factor = max(1, int(np.ceil(max(int(first.Rows), int(first.Columns)) / max_size)))

    # Second pass: pixel data, one slice at a time
    images = []
    for f, header in slices:
        ds = pydicom.dcmread(f)
        slope = float(header.get("RescaleSlope", 1) or 1)
        intercept = float(header.get("RescaleIntercept", 0) or 0)
        image = ds.pixel_array.astype(np.float32) * slope + intercept
        images.append(_block_mean(image, factor).astype(np.float32))
    hu = np.stack(images)

    dy, dx = (float(v) * factor for v in first.PixelSpacing)
    positions = [position(item) for item in slices]
    if len(positions) > 1:
        dz = float(np.median(np.diff(positions)))
    else:
        dz = float(first.get("SliceThickness", 1.0) or 1.0)
    logger.info(f"Read {hu.shape[0]} slices of {hu.shape[1]} x {hu.shape[2]}, "
                f"voxels {dz:.3g} x {dy:.3g} x {dx:.3g} mm")
    return hu, np.array([dz, dy, dx])
