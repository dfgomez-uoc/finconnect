"""Project package bootstrap for the src-based FinConnect layout.

This keeps imports stable before the project grows a full packaging setup.
"""

from pathlib import Path


_PACKAGE_ROOT = Path(__file__).resolve().parent
_SRC_PACKAGE = _PACKAGE_ROOT / "src" / "finconnect"

if _SRC_PACKAGE.exists():
    __path__.append(str(_SRC_PACKAGE))

