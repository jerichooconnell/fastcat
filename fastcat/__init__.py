""" Let's simulate some CBCTs!"""
import logging as _logging
import sys as _sys

# fastcat reports progress through the "fastcat" logger. Previously the
# root logger was configured at DEBUG level on import, which also turned on
# debug output from every other library (matplotlib, numba, ...).
_logger = _logging.getLogger("fastcat")
if not _logger.handlers:
    _handler = _logging.StreamHandler(_sys.stdout)
    _handler.setFormatter(
        _logging.Formatter(
            "[%(asctime)s] {%(filename)s:%(lineno)d} %(levelname)s - %(message)s"
        )
    )
    _logger.addHandler(_handler)
    _logger.setLevel(_logging.INFO)
    _logger.propagate = False

from fastcat.spectrum import *
from fastcat.detector import *
from fastcat.phantoms import *
from fastcat.simulate import *
from fastcat.utils import *
from fastcat.projectors import set_backend, get_backend, geometry_default
from fastcat.ct import CTPhantom, SchneiderConversion, read_dicom

__version__ = "0.0.5"
