"""FinConnect implementation package."""

from pathlib import Path


_SRC_PACKAGE_ROOT = Path(__file__).resolve().parent
_PROJECT_PACKAGE_ROOT = _SRC_PACKAGE_ROOT.parents[1]

if _PROJECT_PACKAGE_ROOT.exists():
    __path__.append(str(_PROJECT_PACKAGE_ROOT))
