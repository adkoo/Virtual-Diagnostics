"""Virtual diagnostics for particle accelerators.

``VD`` (neural-network virtual diagnostic with MC-dropout / ensemble
uncertainty) lives in :mod:`vd.vd_class`; plotting and analysis helpers in
:mod:`vd.spec_utils`.  ``DATA_DIR`` is the dataset root: ``$VD_DATA_DIR`` if
set, otherwise ``<repo>/data``.
"""

from .spec_utils import DATA_DIR

__all__ = ["VD", "DATA_DIR"]
__version__ = "1.0.0"


def __getattr__(name):
    # import TensorFlow lazily so `import vd` stays light
    if name == "VD":
        from .vd_class import VD

        return VD
    raise AttributeError(f"module 'vd' has no attribute {name!r}")
