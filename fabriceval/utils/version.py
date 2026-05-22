"""SDK compatibility checks for fabriceval dependencies."""

from __future__ import annotations

import logging
import re
from importlib.metadata import PackageNotFoundError, version

logger = logging.getLogger(__name__)

# (min_version, max_version_exclusive) — None means no bound
_SUPPORTED_RANGES: dict[str, tuple[str | None, str | None]] = {
    "openai": ("1.30.0", None),
    "pyspark": ("3.4.0", None),
    "pyodbc": ("5.0.0", None),
    "pandas": ("2.0.0", None),
    "sentence_transformers": ("2.6.0", None),
    "scikit-learn": ("1.3.0", None),
    "delta-spark": ("3.0.0", None),
    "sqlalchemy": ("2.0.0", None),
}


def _parse_version(v: str) -> tuple[int, ...]:
    """Parse a dotted version string into a comparable tuple."""
    parts = []
    for segment in v.split(".")[:3]:
        try:
            parts.append(int(re.sub(r"[^0-9]", "", segment) or "0"))
        except Exception:
            parts.append(0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def check_sdk_compatibility() -> dict[str, dict[str, str | bool]]:
    """Check installed package versions against supported ranges.

    Returns:
        Dict mapping package name to {installed, required_min, compatible}.
        Logs a warning for any incompatible or missing package.
    """
    import re

    results: dict[str, dict[str, str | bool]] = {}

    for pkg, (min_ver, max_ver) in _SUPPORTED_RANGES.items():
        try:
            installed = version(pkg)
        except PackageNotFoundError:
            installed = None

        if installed is None:
            compatible = False
            logger.warning(
                "fabriceval: package '%s' is not installed. "
                "Run: pip install %s>=%s",
                pkg,
                pkg,
                min_ver or "latest",
            )
        else:
            iv = _parse_version(installed)
            min_ok = _parse_version(min_ver) <= iv if min_ver else True
            max_ok = iv < _parse_version(max_ver) if max_ver else True
            compatible = min_ok and max_ok

            if not compatible:
                logger.warning(
                    "fabriceval: '%s==%s' may be incompatible. "
                    "Supported: >=%s%s. Some features may not work as expected.",
                    pkg,
                    installed,
                    min_ver or "any",
                    f", <{max_ver}" if max_ver else "",
                )

        results[pkg] = {
            "installed": installed or "not installed",
            "required_min": min_ver or "any",
            "compatible": compatible,
        }

    return results
