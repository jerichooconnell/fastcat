"""Tests for CT phantoms (fastcat/ct.py): Schneider conversion and DICOM."""
import os
import random
import tempfile
import unittest

import numpy as np

import fastcat as fc
from fastcat import ct

try:
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
except ImportError:  # pragma: no cover
    pydicom = None


def write_dicom_series(folder, hu, spacing, intercept=-1024):
    """Write a CT image (HU, [z, y, x]) as axial DICOM slices in random file order."""
    dz, dy, dx = spacing
    study, series = generate_uid(), generate_uid()
    order = list(range(hu.shape[0]))
    random.Random(0).shuffle(order)
    for n, k in enumerate(order):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID = study, series
        ds.Modality, ds.PatientName, ds.PatientID = "CT", "Synthetic^Phantom", "0"
        ds.Rows, ds.Columns = hu.shape[1], hu.shape[2]
        ds.PixelSpacing = [dy, dx]
        ds.SliceThickness = dz
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0.0, 0.0, 100.0 + k * dz]
        ds.InstanceNumber = k + 1
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleIntercept, ds.RescaleSlope = intercept, 1
        ds.PixelData = np.round(hu[k] - intercept).astype(np.int16).tobytes()
        ds.save_as(os.path.join(folder, f"img{n:03d}.dcm"), enforce_file_format=True)


class SchneiderTest(unittest.TestCase):
    def setUp(self):
        self.conv = ct.SchneiderConversion()

    def test_density_calibration(self):
        # Schneider's piecewise-linear HU to mass density
        self.assertAlmostEqual(float(self.conv.density(0)), 1.018, places=6)
        self.assertAlmostEqual(float(self.conv.density(-1000)), 0.00121, places=6)
        self.assertAlmostEqual(float(self.conv.density(1000)), 1.017 + 0.000592 * 1000, places=6)
        corrected = ct.SchneiderConversion(density_correction=True)
        self.assertAlmostEqual(float(corrected.density(0)), 1.018 * 0.9708, places=3)

    def test_material_bins(self):
        self.assertEqual(self.conv.n_materials, 25)
        index = self.conv.material_index([-1024, -960, -700, 0, 40, 1000, 5000])
        np.testing.assert_array_equal(index, [0, 0, 1, 5, 7, 18, 24])

    def test_attenuation_close_to_water(self):
        # HU 0 is soft tissue, not water: it matches water near CT effective
        # energies (and at MV), but has less photoelectric absorption at low
        # energies because it contains carbon.
        water = fc.get_mu("water")
        for energy in (60, 100, 300, 1000):
            self.assertAlmostEqual(float(self.conv.mu(0, energy)) / float(water(energy)), 1.0, delta=0.02)
        self.assertLess(float(self.conv.mu(0, 20)), float(water(20)))

    def test_custom_density_curve(self):
        custom = self.conv.with_density_curve([-1000, 0, 3000], [0.0, 1.0, 3.0])
        self.assertAlmostEqual(float(custom.density(0)), 1.0)
        self.assertAlmostEqual(float(custom.density(1500)), 2.0)
        self.assertEqual(int(custom.material_index(0)), int(self.conv.material_index(0)))


class CTPhantomTest(unittest.TestCase):
    def test_projection_of_water_like_cylinder(self):
        # 8 cm diameter cylinder of HU 0, seen with a 300 keV beam and no
        # scatter or blur: the central projection is 0.97 * mu * path (mm)
        n = 96
        xy = (np.arange(n) - (n - 1) / 2) * 1.0
        Y, X = np.meshgrid(xy, xy, indexing="ij")
        hu = np.full((8, n, n), -1000.0, dtype=np.float32)
        hu[:, X**2 + Y**2 <= 40**2] = 0.0
        phantom = fc.CTPhantom(hu, (2.0, 1.0, 1.0), n_rows=8)
        self.assertGreaterEqual(phantom.geomet.nDetector[1], 160)
        s = fc.Spectrum()
        s.load("Varian_truebeam_phasespace")
        s.x = np.array([290, 300, 310, 3000])
        s.y = np.array([0, 1, 0, 0])
        det = fc.Detector(s, "CuGOS-784-micrometer")
        angles = np.array([0.0, np.pi / 2])
        phantom.return_projs(det, s, angles, mgy=0.0, scat_on=False, convolve_on=False)
        expected = 0.97 * float(phantom.conversion.mu(0, 300)) * 8.0 * 10
        self.assertAlmostEqual(float(np.max(phantom.proj[0])), expected, delta=0.02 * expected)


@unittest.skipIf(pydicom is None, "pydicom is not installed")
class DicomTest(unittest.TestCase):
    def test_read_series_sorted_and_rescaled(self):
        rng = np.random.default_rng(0)
        hu = rng.integers(-1000, 2000, size=(6, 16, 20)).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            write_dicom_series(folder, hu, (2.5, 0.8, 0.9))
            read, spacing = fc.read_dicom(folder)
            phantom = fc.CTPhantom.from_dicom(folder, n_rows=16)
        np.testing.assert_array_equal(read, hu)
        np.testing.assert_allclose(spacing, [2.5, 0.8, 0.9])
        self.assertEqual(phantom.phantom.shape, hu.shape)

    def test_read_downsampled(self):
        hu = np.arange(3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8)
        with tempfile.TemporaryDirectory() as folder:
            write_dicom_series(folder, hu, (2.0, 0.5, 0.5))
            small, spacing = fc.read_dicom(folder, max_size=4)
        np.testing.assert_allclose(small, hu.reshape(3, 4, 2, 4, 2).mean(axis=(2, 4)))
        np.testing.assert_allclose(spacing, [2.0, 1.0, 1.0])

    def test_real_ct_slice(self):
        from pydicom.data import get_testdata_file

        path = get_testdata_file("CT_small.dcm")
        hu, spacing = fc.read_dicom(path)
        ds = pydicom.dcmread(path)
        self.assertEqual(hu.shape, (1, 128, 128))
        np.testing.assert_array_equal(hu[0], ds.pixel_array * 1.0 + float(ds.RescaleIntercept))
        self.assertAlmostEqual(spacing[1], 0.661468, places=5)


if __name__ == "__main__":
    unittest.main()
