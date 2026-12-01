"""
Simulate a CBCT scan of a patient CT: read DICOM, convert Hounsfield units
to materials and densities (Schneider method), simulate and reconstruct.

Usage:  python 07_ct_phantom.py [output_folder] [dicom_folder]

Without a DICOM folder, the script writes a synthetic head CT series and
uses that, so it runs anywhere. Needs pydicom (pip install pydicom).
"""
import os
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np

import fastcat as fc


def synthetic_head_dicom(folder, n=256, n_slices=24, pixel=1.0, slice_mm=2.5):
    """Write a simple head-like CT series (HU) as DICOM files in folder."""
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    xy = (np.arange(n) - (n - 1) / 2) * pixel
    Y, X = np.meshgrid(xy, xy, indexing="ij")
    hu = np.full((n_slices, n, n), -1000.0)
    for k in range(n_slices):
        z = (k - (n_slices - 1) / 2) * slice_mm
        scale = np.sqrt(max(0.0, 1 - (z / 120) ** 2))       # head narrows away from the centre
        a, b = 75 * scale, 92 * scale                       # semi-axes (mm)
        r = np.sqrt((X / a) ** 2 + (Y / b) ** 2)
        hu[k][r <= 1.0] = -90                               # skin and fat
        hu[k][r <= 0.97] = 1100                             # skull
        hu[k][r <= 0.89] = 38                               # brain
        hu[k][(np.abs(X) < 9) & (np.abs(Y + 5) < 22) & (r <= 0.89)] = 8   # ventricles
        sinus = ((X / 14) ** 2 + ((Y + 0.8 * b) / 9) ** 2) <= 1
        hu[k][sinus] = -950                                 # frontal sinus (air)
    rng = np.random.default_rng(0)
    hu += rng.normal(0, 8, hu.shape) * (hu > -500)          # a little CT noise

    study, series = generate_uid(), generate_uid()
    for k in range(n_slices):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID = study, series
        ds.Modality, ds.PatientName, ds.PatientID = "CT", "Synthetic^Head", "0"
        ds.Rows = ds.Columns = n
        ds.PixelSpacing = [pixel, pixel]
        ds.SliceThickness = slice_mm
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [float(xy[0]), float(xy[0]), k * slice_mm]
        ds.InstanceNumber = k + 1
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
        ds.PixelData = np.round(hu[k] + 1024).astype(np.int16).tobytes()
        ds.save_as(os.path.join(folder, f"slice{k:03d}.dcm"), enforce_file_format=True)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    if len(sys.argv) > 2:
        dicom_folder = sys.argv[2]
    else:
        dicom_folder = tempfile.mkdtemp(prefix="fastcat_ct_")
        synthetic_head_dicom(dicom_folder)

    # 1. Read the CT and convert it with the default Schneider conversion
    hu, spacing = fc.read_dicom(dicom_folder)
    phantom = fc.CTPhantom(hu, spacing, n_rows=64)
    print(f"CT {hu.shape}, voxels {spacing} mm, detector {phantom.geomet.nDetector}")

    mid = hu.shape[0] // 2
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    im = ax[0].imshow(hu[mid], cmap="gray", vmin=-200, vmax=1400)
    fig.colorbar(im, ax=ax[0], label="HU", shrink=0.8)
    ax[0].set_title("CT slice")
    im = ax[1].imshow(phantom.phantom[mid] + 1, cmap="viridis", vmin=1, vmax=25)
    fig.colorbar(im, ax=ax[1], label="Schneider material", shrink=0.8)
    ax[1].set_title("Materials")
    im = ax[2].imshow(phantom.density[mid], cmap="magma", vmin=0, vmax=2)
    fig.colorbar(im, ax=ax[2], label="Density (g/cm³)", shrink=0.8)
    ax[2].set_title("Density")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ct_conversion.png"), dpi=110)

    # 2. Simulate a kV CBCT scan and reconstruct it
    s = fc.calculate_spectrum(100, 14, 3, 50, monitor=None)
    s.attenuate(0.4, fc.get_mu(z=13))
    det = fc.Detector(s, "CsI-784-micrometer")
    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    phantom.return_projs(det, s, angles, mgy=0.05)
    phantom.reconstruct("FDK", filt="hamming")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    ax[0].imshow(phantom.proj[0], cmap="gray", aspect="auto")
    ax[0].set_title("Projection at 0°")
    im = ax[1].imshow(phantom.img[mid], cmap="gray", vmin=0.15, vmax=0.35)
    ax[1].set_title("FDK reconstruction")
    ax[1].axis("off")
    fig.colorbar(im, ax=ax[1], label="μ (1/cm)", shrink=0.85)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ct_reconstruction.png"), dpi=110)
    print("Saved ct_conversion.png and ct_reconstruction.png")
