#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Cone-beam projection and reconstruction backends for fastcat.

fastcat was built on TIGRE, which needs an NVIDIA GPU with CUDA. This module
puts a small backend-agnostic layer in front of the operations fastcat uses,
so the same code runs with or without a GPU:

    geometry_default(nVoxel)                    TIGRE's default cone-beam geometry
    forward_project(img, geo, angles)           tigre.Ax
    backproject(proj, geo, angles, weighting)   tigre.Atb
    fdk(proj, geo, angles, filter)              tigre.algorithms.fdk
    cgls(proj, geo, angles, niter)              tigre.algorithms.cgls

Backends
--------
"tigre"  TIGRE on a CUDA GPU (the original behaviour and the fastest option).
"cpu"    The CPU implementation in this module. It follows TIGRE's geometry
         conventions and re-implements TIGRE's interpolated ray-marching
         projector, so it produces the same projections as the GPU path up to
         floating-point/interpolation round-off. With numba installed the
         kernels are JIT-compiled and multi-threaded; without it a much slower
         NumPy/SciPy fallback is used.
"auto"   (default) TIGRE when it can be imported and runs, otherwise CPU.

Choose with ``fastcat.set_backend("cpu")`` or the ``FASTCAT_BACKEND``
environment variable (``auto``, ``cpu``, ``tigre``/``gpu``).

Conventions (identical to TIGRE's Python interface)
---------------------------------------------------
* Images are indexed ``img[z, y, x]``; ``nVoxel``, ``sVoxel``, ``dVoxel`` and
  ``offOrigin`` are ordered (z, y, x).
* Projections are indexed ``proj[angle, v, u]``; ``nDetector``, ``dDetector``
  and ``offDetector`` are ordered (v, u).
* At angle 0 the source is at (+DSO, 0, 0) and the detector plane at
  x = -(DSD - DSO). The source/detector pair rotates about z by ``angle``
  (radians, counter-clockwise).
* Detector column u increases along +y (before rotation); detector row v = 0
  is at the top (+z).
* Line integrals are in mm x (image units), exactly like ``tigre.Ax``.
"""

import copy
import logging
import math
import os

import numpy as np
from scipy.ndimage import map_coordinates

logger = logging.getLogger(__name__)

__all__ = [
    "ConeGeometry",
    "geometry_default",
    "set_backend",
    "get_backend",
    "has_numba",
    "forward_project",
    "backproject",
    "fdk",
    "cgls",
    "FDK_FILTERS",
]

FDK_FILTERS = ("ram_lak", "shepp_logan", "cosine", "hamming", "hann")

# ---------------------------------------------------------------------------
# Optional acceleration with numba
# ---------------------------------------------------------------------------
_USE_NUMBA = os.environ.get("FASTCAT_NUMBA", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
try:
    if not _USE_NUMBA:
        raise ImportError("disabled with FASTCAT_NUMBA=0")
    import numba

    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover - depends on the environment
    numba = None
    _HAVE_NUMBA = False


def has_numba():
    """True when the CPU backend runs the compiled, multi-threaded kernels."""
    return _HAVE_NUMBA


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------
_VALID_BACKENDS = ("auto", "cpu", "tigre")
_BACKEND_ALIASES = {"gpu": "tigre", "cuda": "tigre"}


def _normalise_backend(name):
    key = str(name).strip().lower()
    key = _BACKEND_ALIASES.get(key, key)
    if key not in _VALID_BACKENDS:
        raise ValueError(
            f"Unknown backend {name!r}. Use 'auto', 'cpu' or 'tigre' (alias 'gpu')."
        )
    return key


_backend = _normalise_backend(os.environ.get("FASTCAT_BACKEND", "auto"))
_tigre_module = None
_tigre_import_error = None
_tigre_import_attempted = False
_tigre_runtime_failed = False
_cpu_announced = False


def _import_tigre():
    """Import TIGRE once; return the module or None if it is unavailable."""
    global _tigre_module, _tigre_import_error, _tigre_import_attempted
    if not _tigre_import_attempted:
        _tigre_import_attempted = True
        try:
            import tigre
            import tigre.algorithms  # noqa: F401

            _tigre_module = tigre
        except Exception as exc:  # ImportError, or OSError if CUDA DLLs are missing
            _tigre_import_error = exc
    return _tigre_module


def set_backend(name="auto"):
    """
    Select the projector/reconstruction backend.

    Parameters
    ----------
    name: str
        'auto' (TIGRE GPU if it works, otherwise CPU), 'cpu', or 'tigre'
        (alias 'gpu'). Selecting 'tigre' also clears an earlier GPU failure
        so the GPU is retried.
    """
    global _backend, _tigre_runtime_failed
    key = _normalise_backend(name)
    if key == "tigre" and _import_tigre() is None:
        raise ImportError(
            "The TIGRE (GPU) backend was requested but TIGRE could not be "
            f"imported: {_tigre_import_error}"
        )
    _backend = key
    _tigre_runtime_failed = False
    logger.info(f"Projector backend set to '{key}' (active: {get_backend()})")


def get_backend():
    """Return the backend the next projection will use: 'tigre' or 'cpu'."""
    return "tigre" if _use_tigre() else "cpu"


def _use_tigre(backend=None):
    choice = _backend if backend is None else _normalise_backend(backend)
    if choice == "cpu":
        return False
    if choice == "tigre":
        return True
    return (not _tigre_runtime_failed) and _import_tigre() is not None


def _dispatch(what, backend, tigre_call, cpu_call):
    """Run ``tigre_call(tigre)`` or ``cpu_call()`` according to the backend."""
    global _tigre_runtime_failed, _cpu_announced
    choice = _backend if backend is None else _normalise_backend(backend)
    if _use_tigre(choice):
        tigre = _import_tigre()
        if tigre is None:
            raise ImportError(
                f"The TIGRE (GPU) backend was requested but TIGRE could not be imported: "
                f"{_tigre_import_error}"
            )
        try:
            return tigre_call(tigre)
        except Exception as exc:
            if choice == "tigre":
                raise
            _tigre_runtime_failed = True
            logger.warning(
                f"TIGRE {what} failed ({type(exc).__name__}: {exc}). Falling back to the "
                "CPU backend for the rest of this session; call "
                "fastcat.set_backend('tigre') to retry the GPU."
            )
    if not _cpu_announced:
        _cpu_announced = True
        reason = (
            "selected with set_backend/FASTCAT_BACKEND"
            if choice == "cpu"
            else f"TIGRE unavailable: {_tigre_import_error}"
            if _tigre_import_error is not None
            else "TIGRE failed at runtime"
        )
        speed = (
            "numba-compiled, multi-threaded"
            if _HAVE_NUMBA
            else "pure NumPy (slow; `pip install numba` for a large speed-up)"
        )
        logger.info(f"Using the CPU projector ({speed}); {reason}")
    return cpu_call()


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
_GEOMETRY_FIELDS = (
    "DSD",
    "DSO",
    "nDetector",
    "dDetector",
    "sDetector",
    "nVoxel",
    "sVoxel",
    "dVoxel",
    "offOrigin",
    "offDetector",
    "rotDetector",
    "accuracy",
    "COR",
    "mode",
)


class ConeGeometry:
    """
    Cone-beam CT geometry with the same attributes and defaults as
    ``tigre.geometry_default``. It works without TIGRE installed and is
    converted to a TIGRE geometry automatically when the GPU backend is used.

    Attributes (units mm, ordering as in TIGRE)
    -------------------------------------------
    DSD, DSO: source-detector and source-origin distances
    nDetector, dDetector, sDetector: detector pixels, pixel size, total size (v, u)
    nVoxel, dVoxel, sVoxel: image voxels, voxel size, total size (z, y, x)
    offOrigin (z, y, x), offDetector (v, u), rotDetector, COR: offsets
    accuracy: forward-projection sample spacing in voxels (default 0.5)
    """

    def __init__(self, high_resolution=False, nVoxel=None):
        self.DSD = 1536
        self.DSO = 1000
        if nVoxel is not None:
            nVoxel = np.array(nVoxel)
            self.nDetector = np.array((nVoxel[1], nVoxel[2]))
            self.dDetector = np.array((0.8, 0.8))
            self.nVoxel = nVoxel
            self.sVoxel = np.array((256, 256, 256))
        elif high_resolution:
            self.nDetector = np.array((512, 512))
            self.dDetector = np.array((0.8, 0.8))
            self.nVoxel = np.array((256, 256, 256))
            self.sVoxel = np.array((256, 256, 256))
        else:
            self.nDetector = np.array((128, 128))
            self.dDetector = np.array((0.8, 0.8)) * 4
            self.nVoxel = np.array((64, 64, 64))
            self.sVoxel = np.array((256, 256, 256))
        self.sDetector = self.nDetector * self.dDetector
        self.dVoxel = self.sVoxel / self.nVoxel
        self.offOrigin = np.array((0, 0, 0))
        self.offDetector = np.array((0, 0))
        self.rotDetector = np.array((0, 0, 0))
        self.accuracy = 0.5
        self.COR = 0
        self.mode = "cone"
        self.filter = None

    def copy(self):
        return copy.deepcopy(self)

    def __str__(self):
        return (
            "fastcat cone-beam geometry\n"
            "-----\n"
            f"Distance from source to detector (DSD) = {self.DSD} mm\n"
            f"Distance from source to origin (DSO) = {self.DSO} mm\n"
            "-----\n"
            f"Number of detector pixels (nDetector) = {self.nDetector}\n"
            f"Size of each pixel (dDetector) = {self.dDetector} mm\n"
            f"Total size of the detector (sDetector) = {self.sDetector} mm\n"
            "-----\n"
            f"Number of voxels (nVoxel) = {self.nVoxel}\n"
            f"Total size of the image (sVoxel) = {self.sVoxel} mm\n"
            f"Size of each voxel (dVoxel) = {self.dVoxel} mm\n"
            "-----\n"
            f"Offset of image from origin (offOrigin) = {self.offOrigin} mm\n"
            f"Offset of detector (offDetector) = {self.offDetector} mm\n"
            f"Rotation of the detector (rotDetector) = {self.rotDetector} rad\n"
            f"Centre of rotation offset (COR) = {self.COR} mm\n"
            f"Samples per voxel of forward projection (accuracy) = {self.accuracy}\n"
        )

    __repr__ = __str__


def geometry_default(high_resolution=False, nVoxel=None):
    """Drop-in replacement for ``tigre.geometry_default`` that needs no GPU."""
    return ConeGeometry(high_resolution=high_resolution, nVoxel=nVoxel)


def _as_tigre_geometry(geo, tigre):
    """Return a TIGRE geometry with the same parameters as ``geo``."""
    if hasattr(geo, "check_geo"):  # already a TIGRE geometry
        return geo
    tgeo = tigre.geometry_default(nVoxel=np.array(geo.nVoxel))
    for name in _GEOMETRY_FIELDS:
        if hasattr(geo, name):
            setattr(tgeo, name, copy.deepcopy(getattr(geo, name)))
    return tgeo


class _CpuGeometry:
    """Per-angle geometry arrays used by the CPU kernels."""

    def __init__(self, geo, angles):
        angles = np.asarray(angles, dtype=np.float64)
        if angles.ndim == 0:
            angles = angles.reshape(1)
        if angles.ndim == 2:
            if angles.shape[1] != 3:
                raise ValueError("2-D angles must have shape (n_angles, 3)")
            if np.any(angles[:, 1:] != 0):
                raise NotImplementedError(
                    "The CPU backend only supports rotation about z; the second "
                    "and third Euler angles must be zero."
                )
            angles = angles[:, 0]
        if angles.ndim != 1 or angles.size == 0:
            raise ValueError("angles must be a non-empty 1-D array (radians)")
        self.angles = angles
        nang = angles.size
        self.nang = nang

        mode = getattr(geo, "mode", "cone") or "cone"
        if str(mode).lower() != "cone":
            raise NotImplementedError(
                "The CPU backend only implements cone-beam geometry (geo.mode='cone')."
            )
        if np.any(np.asarray(getattr(geo, "rotDetector", 0)) != 0):
            raise NotImplementedError(
                "The CPU backend does not support detector rotation (geo.rotDetector)."
            )

        def per_angle(name, default):
            value = np.asarray(getattr(geo, name, default), dtype=np.float64).ravel()
            if value.size == 1:
                return np.full(nang, value[0])
            if value.size == nang:
                return value.copy()
            raise ValueError(f"geo.{name} must be a scalar or have one value per angle")

        def per_angle_vec(name, width):
            value = getattr(geo, name, None)
            value = np.zeros(width) if value is None else np.asarray(value, np.float64)
            if value.size == width:
                return np.tile(value.reshape(width), (nang, 1))
            if value.shape == (nang, width):
                return value.copy()
            raise ValueError(
                f"geo.{name} must have shape ({width},) or (n_angles, {width})"
            )

        self.DSO = per_angle("DSO", 1000)
        self.DSD = per_angle("DSD", 1536)
        self.COR = per_angle("COR", 0)
        self.off_origin = per_angle_vec("offOrigin", 3)  # (z, y, x)
        self.off_detector = per_angle_vec("offDetector", 2)  # (v, u)

        self.nvox = tuple(int(n) for n in np.asarray(geo.nVoxel).ravel())  # z, y, x
        self.dvox = np.asarray(geo.dVoxel, dtype=np.float64).ravel()  # z, y, x
        if len(self.nvox) != 3 or self.dvox.size != 3:
            raise ValueError("geo.nVoxel and geo.dVoxel need three entries (z, y, x)")
        if hasattr(geo, "sVoxel") and not np.allclose(
            np.asarray(geo.sVoxel, dtype=np.float64), self.dvox * np.array(self.nvox)
        ):
            logger.warning(
                "geo.sVoxel != geo.dVoxel * geo.nVoxel; the CPU backend uses "
                "dVoxel and nVoxel (update geo.dVoxel = geo.sVoxel / geo.nVoxel)."
            )
        self.ndet = tuple(int(n) for n in np.asarray(geo.nDetector).ravel())  # v, u
        self.ddet = np.asarray(geo.dDetector, dtype=np.float64).ravel()  # v, u
        self.accuracy = float(getattr(geo, "accuracy", 0.5) or 0.5)

        if np.any(self.DSO <= 0) or np.any(self.DSD <= self.DSO):
            raise ValueError("Geometry needs 0 < DSO < DSD")

        # Voxel-centre coordinates (mm) of the image centred on the origin
        nz, ny, nx = self.nvox
        dz, dy, dx = self.dvox
        self.zs = (np.arange(nz) - (nz - 1) / 2.0) * dz
        self.ys = (np.arange(ny) - (ny - 1) / 2.0) * dy
        self.xs = (np.arange(nx) - (nx - 1) / 2.0) * dx

    def ray_geometry(self):
        """
        Source position, first detector pixel and detector steps for every
        angle, expressed in voxel-index coordinates (x, y, z) where the voxel
        img[k, j, i] is centred at (i, j, k). Mirrors TIGRE's computeDeltas.
        """
        nang = self.nang
        nv, nu = self.ndet
        dv, du = self.ddet
        zeros = np.zeros(nang)
        off_v = self.off_detector[:, 0]
        off_u = self.off_detector[:, 1]

        src = np.stack([self.DSO, self.COR, zeros], axis=1)
        det0 = np.stack(
            [
                -(self.DSD - self.DSO),
                du * (-nu / 2.0 + 0.5) + off_u + self.COR,
                dv * (nv / 2.0 - 0.5) + off_v,
            ],
            axis=1,
        )
        e_u = np.tile([0.0, du, 0.0], (nang, 1))
        e_v = np.tile([0.0, 0.0, -dv], (nang, 1))

        c = np.cos(self.angles)[:, None]
        s = np.sin(self.angles)[:, None]

        def rotate(p):
            return np.stack(
                [c[:, 0] * p[:, 0] - s[:, 0] * p[:, 1],
                 s[:, 0] * p[:, 0] + c[:, 0] * p[:, 1],
                 p[:, 2]],
                axis=1,
            )

        src, det0, e_u, e_v = rotate(src), rotate(det0), rotate(e_u), rotate(e_v)

        nz, ny, nx = self.nvox
        d_xyz = self.dvox[::-1]  # (dx, dy, dz)
        centre = (np.array([nx, ny, nz], dtype=np.float64) - 1.0) / 2.0
        off_xyz = self.off_origin[:, ::-1]

        def to_index(p):
            return (p - off_xyz) / d_xyz + centre

        return (
            np.ascontiguousarray(to_index(src)),
            np.ascontiguousarray(to_index(det0)),
            np.ascontiguousarray(e_u / d_xyz),
            np.ascontiguousarray(e_v / d_xyz),
            np.ascontiguousarray(d_xyz),
        )


# ---------------------------------------------------------------------------
# numba kernels
# ---------------------------------------------------------------------------
if _HAVE_NUMBA:

    @numba.njit(cache=True, fastmath=True, nogil=True)
    def _trilinear_zero(vol, x, y, z):
        # Linear interpolation with zero outside the volume (CUDA border mode)
        nz, ny, nx = vol.shape
        xf = math.floor(x)
        yf = math.floor(y)
        zf = math.floor(z)
        fx = x - xf
        fy = y - yf
        fz = z - zf
        x0 = int(xf)
        y0 = int(yf)
        z0 = int(zf)
        if 0 <= x0 and x0 + 1 < nx and 0 <= y0 and y0 + 1 < ny and 0 <= z0 and z0 + 1 < nz:
            c00 = vol[z0, y0, x0] + fx * (vol[z0, y0, x0 + 1] - vol[z0, y0, x0])
            c01 = vol[z0, y0 + 1, x0] + fx * (vol[z0, y0 + 1, x0 + 1] - vol[z0, y0 + 1, x0])
            c10 = vol[z0 + 1, y0, x0] + fx * (vol[z0 + 1, y0, x0 + 1] - vol[z0 + 1, y0, x0])
            c11 = vol[z0 + 1, y0 + 1, x0] + fx * (
                vol[z0 + 1, y0 + 1, x0 + 1] - vol[z0 + 1, y0 + 1, x0]
            )
            c0 = c00 + fy * (c01 - c00)
            c1 = c10 + fy * (c11 - c10)
            return c0 + fz * (c1 - c0)
        total = 0.0
        for kz in range(2):
            zi = z0 + kz
            if zi < 0 or zi >= nz:
                continue
            wz = fz if kz == 1 else 1.0 - fz
            for ky in range(2):
                yi = y0 + ky
                if yi < 0 or yi >= ny:
                    continue
                wy = fy if ky == 1 else 1.0 - fy
                for kx in range(2):
                    xi = x0 + kx
                    if xi < 0 or xi >= nx:
                        continue
                    wx = fx if kx == 1 else 1.0 - fx
                    total += wz * wy * wx * vol[zi, yi, xi]
        return total

    @numba.njit(cache=True, fastmath=True, nogil=True)
    def _bilinear_zero(proj, a, r, c):
        nv = proj.shape[1]
        nu = proj.shape[2]
        if not (-1.0 < r < nv and -1.0 < c < nu):
            return 0.0
        rf = math.floor(r)
        cf = math.floor(c)
        fr = r - rf
        fc = c - cf
        r0 = int(rf)
        c0 = int(cf)
        if 0 <= r0 and r0 + 1 < nv and 0 <= c0 and c0 + 1 < nu:
            top = proj[a, r0, c0] + fc * (proj[a, r0, c0 + 1] - proj[a, r0, c0])
            bot = proj[a, r0 + 1, c0] + fc * (proj[a, r0 + 1, c0 + 1] - proj[a, r0 + 1, c0])
            return top + fr * (bot - top)
        total = 0.0
        for kr in range(2):
            ri = r0 + kr
            if ri < 0 or ri >= nv:
                continue
            wr = fr if kr == 1 else 1.0 - fr
            for kc in range(2):
                ci = c0 + kc
                if ci < 0 or ci >= nu:
                    continue
                wc = fc if kc == 1 else 1.0 - fc
                total += wr * wc * proj[a, ri, ci]
        return total

    @numba.njit(parallel=True, cache=True, fastmath=True)
    def _forward_numba(vol, src, det0, e_u, e_v, vox, accuracy, out):
        nang, nv, nu = out.shape
        nz, ny, nx = vol.shape
        upper_x = float(nx)
        upper_y = float(ny)
        upper_z = float(nz)
        for job in numba.prange(nang * nv):
            a = job // nv
            v = job - a * nv
            sx = src[a, 0]
            sy = src[a, 1]
            sz = src[a, 2]
            for u in range(nu):
                px = det0[a, 0] + u * e_u[a, 0] + v * e_v[a, 0]
                py = det0[a, 1] + u * e_u[a, 1] + v * e_v[a, 1]
                pz = det0[a, 2] + u * e_u[a, 2] + v * e_v[a, 2]
                dx = px - sx
                dy = py - sy
                dz = pz - sz
                length = math.sqrt(dx * dx + dy * dy + dz * dz)
                nsamp = math.ceil(length / accuracy)
                if nsamp < 1.0:
                    out[a, v, u] = 0.0
                    continue
                stx = dx / nsamp
                sty = dy / nsamp
                stz = dz / nsamp
                # Clip the sample range to the support of the interpolated
                # volume, [-1, n] in each axis.
                tmin = 0.0
                tmax = nsamp
                hit = True
                if stx != 0.0:
                    t1 = (-1.0 - sx) / stx
                    t2 = (upper_x - sx) / stx
                    tmin = max(tmin, min(t1, t2))
                    tmax = min(tmax, max(t1, t2))
                elif sx <= -1.0 or sx >= upper_x:
                    hit = False
                if sty != 0.0:
                    t1 = (-1.0 - sy) / sty
                    t2 = (upper_y - sy) / sty
                    tmin = max(tmin, min(t1, t2))
                    tmax = min(tmax, max(t1, t2))
                elif sy <= -1.0 or sy >= upper_y:
                    hit = False
                if stz != 0.0:
                    t1 = (-1.0 - sz) / stz
                    t2 = (upper_z - sz) / stz
                    tmin = max(tmin, min(t1, t2))
                    tmax = min(tmax, max(t1, t2))
                elif sz <= -1.0 or sz >= upper_z:
                    hit = False
                total = 0.0
                if hit and tmax >= tmin:
                    i0 = int(math.ceil(tmin))
                    i1 = int(math.floor(tmax))
                    for i in range(i0, i1 + 1):
                        total += _trilinear_zero(vol, sx + i * stx, sy + i * sty, sz + i * stz)
                step_mm = math.sqrt(
                    (stx * vox[0]) ** 2 + (sty * vox[1]) ** 2 + (stz * vox[2]) ** 2
                )
                out[a, v, u] = total * step_mm

    @numba.njit(parallel=True, cache=True, fastmath=True)
    def _backproject_numba(
        proj, xs, ys, zs, off_o, cosa, sina, dso, dsd, cor, off_d, dv, du, wscale,
        obliquity, out,
    ):
        nang, nv, nu = proj.shape
        nz, ny, nx = out.shape
        half_u = nu * 0.5 - 0.5
        half_v = nv * 0.5 - 0.5
        for job in numba.prange(nz * ny):
            k = job // ny
            j = job - k * ny
            for a in range(nang):
                z = zs[k] + off_o[a, 0]
                y = ys[j] + off_o[a, 1]
                c = cosa[a]
                s = sina[a]
                for i in range(nx):
                    x = xs[i] + off_o[a, 2]
                    xr = c * x + s * y
                    yr = -s * x + c * y - cor[a]
                    dist = dso[a] - xr
                    if dist <= 0.0:
                        continue
                    t = dsd[a] / dist
                    ud = t * yr
                    vd = t * z
                    fu = (ud - off_d[a, 1]) / du + half_u
                    fv = half_v - (vd - off_d[a, 0]) / dv
                    val = _bilinear_zero(proj, a, fv, fu)
                    if val == 0.0:
                        continue
                    w = wscale[a] / (dist * dist)
                    if obliquity:
                        w *= math.sqrt(dsd[a] * dsd[a] + ud * ud + vd * vd)
                    out[k, j, i] += val * w


# ---------------------------------------------------------------------------
# NumPy/SciPy fallbacks (used when numba is not installed)
# ---------------------------------------------------------------------------
def _forward_numpy(vol, src, det0, e_u, e_v, vox, accuracy, out):
    nang, nv, nu = out.shape
    nz, ny, nx = vol.shape
    upper = np.array([nx, ny, nz], dtype=np.float64)
    us = np.arange(nu, dtype=np.float64)[:, None]
    for a in range(nang):
        for v in range(nv):
            p = det0[a] + us * e_u[a] + v * e_v[a]
            d = p - src[a]
            nsamp = np.maximum(np.ceil(np.linalg.norm(d, axis=1) / accuracy), 1.0)
            step = d / nsamp[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-1.0 - src[a]) / step
                t2 = (upper - src[a]) / step
            inside = (src[a] > -1.0) & (src[a] < upper)
            lo = np.where(step != 0, np.minimum(t1, t2), np.where(inside, -np.inf, np.inf))
            hi = np.where(step != 0, np.maximum(t1, t2), np.where(inside, np.inf, -np.inf))
            tmin = np.maximum(lo.max(axis=1), 0.0)
            tmax = np.minimum(hi.min(axis=1), nsamp)
            valid = tmax >= tmin
            if not np.any(valid):
                continue
            i = np.arange(math.ceil(tmin[valid].min()), math.floor(tmax[valid].max()) + 1)
            coords = src[a][:, None, None] + step.T[:, :, None] * i[None, None, :]
            samples = map_coordinates(
                vol, coords[::-1], order=1, mode="grid-constant", cval=0.0, prefilter=False
            )
            step_mm = np.sqrt(((step * vox) ** 2).sum(axis=1))
            out[a, v] = np.where(valid, samples.sum(axis=1) * step_mm, 0.0)


def _backproject_numpy(
    proj, xs, ys, zs, off_o, cosa, sina, dso, dsd, cor, off_d, dv, du, wscale,
    obliquity, out,
):
    nang, nv, nu = proj.shape
    for a in range(nang):
        y = ys[:, None] + off_o[a, 1]
        x = xs[None, :] + off_o[a, 2]
        xr = cosa[a] * x + sina[a] * y
        yr = -sina[a] * x + cosa[a] * y - cor[a]
        dist = dso[a] - xr
        valid = dist > 0
        dist = np.where(valid, dist, 1.0)
        t = dsd[a] / dist
        ud = t * yr
        fu = (ud - off_d[a, 1]) / du + nu * 0.5 - 0.5
        weight = np.where(valid, wscale[a] / dist**2, 0.0)
        for k in range(out.shape[0]):
            z = zs[k] + off_o[a, 0]
            vd = t * z
            fv = nv * 0.5 - 0.5 - (vd - off_d[a, 0]) / dv
            vals = map_coordinates(
                proj[a], np.stack([fv, fu]), order=1, mode="grid-constant", cval=0.0,
                prefilter=False,
            )
            w = weight * np.sqrt(dsd[a] ** 2 + ud**2 + vd**2) if obliquity else weight
            out[k] += vals * w


# ---------------------------------------------------------------------------
# CPU implementations
# ---------------------------------------------------------------------------
def _forward_cpu(img, geo, angles):
    g = _CpuGeometry(geo, angles)
    vol = np.ascontiguousarray(img, dtype=np.float32)
    if vol.shape != g.nvox:
        raise ValueError(f"Image shape {vol.shape} does not match geo.nVoxel {g.nvox}")
    src, det0, e_u, e_v, vox = g.ray_geometry()
    out = np.zeros((g.nang,) + g.ndet, dtype=np.float32)
    kernel = _forward_numba if _HAVE_NUMBA else _forward_numpy
    kernel(vol, src, det0, e_u, e_v, vox, g.accuracy, out)
    return out


def _backproject_cpu(proj, geo, angles, weighting="matched"):
    g = _CpuGeometry(geo, angles)
    proj = np.ascontiguousarray(proj, dtype=np.float32)
    if proj.shape != (g.nang,) + g.ndet:
        raise ValueError(
            f"Projection shape {proj.shape} does not match (n_angles,) + geo.nDetector "
            f"= {(g.nang,) + g.ndet}"
        )
    dv, du = g.ddet
    if weighting.lower() == "fdk":
        # FDK distance weighting (DSO / U)^2
        wscale = g.DSO**2
        obliquity = False
    elif weighting.lower() == "matched":
        # Voxel-driven approximation of the adjoint of forward_project: ray
        # density at the voxel times voxel volume.
        wscale = g.DSD * np.prod(g.dvox) / (du * dv)
        obliquity = True
    else:
        raise ValueError("weighting must be 'matched' or 'FDK'")
    out = np.zeros(g.nvox, dtype=np.float32)
    kernel = _backproject_numba if _HAVE_NUMBA else _backproject_numpy
    kernel(
        proj, g.xs, g.ys, g.zs, g.off_origin, np.cos(g.angles), np.sin(g.angles),
        g.DSO, g.DSD, g.COR, g.off_detector, dv, du, np.ascontiguousarray(wscale),
        obliquity, out,
    )
    return out


def _nextpow2(n):
    i = 1
    while 2**i < n:
        i += 1
    return i


def _ramp_filter(filter_name, length):
    """Frequency response of TIGRE's FDK filters (rfft half spectrum)."""
    name = "ram_lak" if filter_name is None else str(filter_name).lower()
    if name not in FDK_FILTERS:
        raise ValueError(f"Unknown FDK filter {filter_name!r}; use one of {FDK_FILTERS}")
    nn = np.arange(-length / 2, length / 2)
    h = np.zeros(nn.shape)
    h[length // 2] = 0.25
    odd = nn % 2 == 1
    h[odd] = -1.0 / (np.pi * nn[odd]) ** 2
    filt = np.abs(np.fft.fft(h))[: length // 2 + 1] * 2
    w = 2 * np.pi * np.arange(filt.size) / length
    if name == "shepp_logan":
        filt[1:] *= np.sin(w[1:] / 2) / (w[1:] / 2)
    elif name == "cosine":
        filt[1:] *= np.cos(w[1:] / 2)
    elif name == "hamming":
        filt[1:] *= 0.54 + 0.46 * np.cos(w[1:])
    elif name == "hann":
        filt[1:] *= (1 + np.cos(w[1:])) / 2
    filt[w > np.pi] = 0
    return filt


def _fdk_cpu(proj, geo, angles, filter="ram_lak"):
    g = _CpuGeometry(geo, angles)
    proj = np.asarray(proj, dtype=np.float32)
    if proj.shape != (g.nang,) + g.ndet:
        raise ValueError(
            f"Projection shape {proj.shape} does not match (n_angles,) + geo.nDetector "
            f"= {(g.nang,) + g.ndet}"
        )
    nv, nu = g.ndet
    dv, du = g.ddet
    # Cosine pre-weighting
    us = (np.arange(nu) - nu / 2 + 0.5) * du
    vs = (np.arange(nv) - nv / 2 + 0.5) * dv
    weighted = np.empty_like(proj)
    for a in range(g.nang):
        uu = us[None, :] + g.off_detector[a, 1]
        vv = vs[:, None] + g.off_detector[a, 0]
        weighted[a] = proj[a] * (g.DSD[a] / np.sqrt(g.DSD[a] ** 2 + uu**2 + vv**2))
    # Ramp filtering along u with zero padding (same filters as TIGRE)
    filt_len = max(64, 2 ** _nextpow2(2 * max(nv, nu)))
    response = _ramp_filter(filter, filt_len)
    filtered = np.empty_like(weighted)
    for a in range(g.nang):
        spectrum = np.fft.rfft(weighted[a], n=filt_len, axis=1)
        filtered[a] = np.fft.irfft(spectrum * response, n=filt_len, axis=1)[:, :nu]
    filtered *= (g.DSD / g.DSO * (2 * np.pi / g.nang) / (4 * du))[:, None, None].astype(
        np.float32
    )
    return _backproject_cpu(filtered, geo, angles, weighting="FDK")


def _cgls_cpu(proj, geo, angles, niter=20):
    b = np.asarray(proj, dtype=np.float32)
    x = np.zeros(tuple(int(n) for n in np.asarray(geo.nVoxel).ravel()), dtype=np.float32)
    r = b.copy()
    p = _backproject_cpu(r, geo, angles, "matched")
    gamma = float(np.vdot(p, p))
    res_prev = float(np.linalg.norm(r))
    just_restarted = False
    for it in range(int(niter)):
        q = _forward_cpu(p, geo, angles)
        qq = float(np.vdot(q, q))
        if qq == 0 or gamma == 0:
            break
        alpha = gamma / qq
        x += alpha * p
        r -= alpha * q
        res = float(np.linalg.norm(r))
        if res > res_prev:
            # The voxel-driven backprojector is only approximately the adjoint
            # of the ray-driven forward projector, which slowly breaks CGLS's
            # conjugacy. Like TIGRE, undo the step and restart from the
            # current image; stop if a restart does not help.
            x -= alpha * p
            if just_restarted:
                logger.info(f"    CGLS stopped at iteration {it + 1}: residual stopped decreasing")
                break
            logger.info(f"    CGLS restarted at iteration {it + 1}")
            r = b - _forward_cpu(x, geo, angles)
            p = _backproject_cpu(r, geo, angles, "matched")
            gamma = float(np.vdot(p, p))
            res_prev = float(np.linalg.norm(r))
            just_restarted = True
            continue
        just_restarted = False
        res_prev = res
        s = _backproject_cpu(r, geo, angles, "matched")
        gamma_new = float(np.vdot(s, s))
        p = s + (gamma_new / gamma) * p
        gamma = gamma_new
        logger.info(f"    CGLS iteration {it + 1}/{niter}, residual {res:.4g}")
    return x


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def forward_project(img, geo, angles, backend=None):
    """
    Cone-beam forward projection (line integrals), equivalent to ``tigre.Ax``.

    Parameters
    ----------
    img: ndarray (nz, ny, nx)
    geo: ConeGeometry or TIGRE geometry
    angles: 1-D array of projection angles in radians
    backend: optional per-call override ('auto', 'cpu', 'tigre')

    Returns
    -------
    float32 ndarray (n_angles, nDetector[0], nDetector[1])
    """
    img = np.ascontiguousarray(img, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float64)
    return _dispatch(
        "forward projection",
        backend,
        lambda tigre: tigre.Ax(img, _as_tigre_geometry(geo, tigre), angles),
        lambda: _forward_cpu(img, geo, angles),
    )


def backproject(proj, geo, angles, weighting="matched", backend=None):
    """
    Cone-beam backprojection, equivalent to ``tigre.Atb``.

    weighting='matched' approximates the adjoint of forward_project (used by
    iterative methods); weighting='FDK' applies FDK's (DSO/U)^2 weights.
    """
    proj = np.ascontiguousarray(proj, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float64)
    return _dispatch(
        "backprojection",
        backend,
        lambda tigre: tigre.Atb(
            proj, _as_tigre_geometry(geo, tigre), angles, backprojection_type=weighting
        ),
        lambda: _backproject_cpu(proj, geo, angles, weighting),
    )


def fdk(proj, geo, angles, filter="ram_lak", backend=None):
    """
    FDK reconstruction, equivalent to ``tigre.algorithms.fdk``.

    filter: one of 'ram_lak', 'shepp_logan', 'cosine', 'hamming', 'hann'
    """
    proj = np.ascontiguousarray(proj, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float64)
    return _dispatch(
        "FDK",
        backend,
        lambda tigre: tigre.algorithms.fdk(
            proj, _as_tigre_geometry(geo, tigre), angles, filter=filter
        ),
        lambda: _fdk_cpu(proj, geo, angles, filter=filter),
    )


def cgls(proj, geo, angles, niter=20, backend=None):
    """CGLS iterative reconstruction, equivalent to ``tigre.algorithms.cgls``."""
    proj = np.ascontiguousarray(proj, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float64)
    return _dispatch(
        "CGLS",
        backend,
        lambda tigre: tigre.algorithms.cgls(
            proj, _as_tigre_geometry(geo, tigre), angles, niter=niter
        ),
        lambda: _cgls_cpu(proj, geo, angles, niter=niter),
    )
