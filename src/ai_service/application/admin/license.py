"""License policy validation for KB document ingestion.

Blocks NonCommercial (NC), NoDerivatives (ND), proprietary, and unknown/empty
licenses per docs/data selection rules.
"""

from __future__ import annotations

import re

from ai_service.domain.errors import ValidationError

_ALLOWED_EXACT: frozenset[str] = frozenset(
    {
        "mit",
        "apache-2.0",
        "apache 2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "mpl-2.0",
        "cc0-1.0",
        "cc0",
        "cc-by-4.0",
        "cc-by-3.0",
        "cc-by-sa-4.0",
        "cc-by-sa-3.0",
        "postgresql",
        "psf-2.0",
        "unlicense",
        "zlib",
        "public-domain",
    }
)

_BLOCKED_TOKENS = re.compile(
    r"(?:^|[\s\-_/])(nc|nd|noncommercial|noderivatives|proprietary|unknown|unlicensed|none|n/a)(?:$|[\s\-_/])",
    re.IGNORECASE,
)


def validate_license(license_spdx: str) -> str:
    """Validate and normalize a document's SPDX license identifier.

    Raises `ValidationError` for empty, unknown, NC, ND, or proprietary licenses.
    """
    cleaned = license_spdx.strip()
    if not cleaned:
        raise ValidationError("Document license is required (unknown/empty licenses are blocked)")

    lowered = cleaned.lower()
    if "all rights reserved" in lowered or _BLOCKED_TOKENS.search(lowered):
        raise ValidationError(
            f"Disallowed document license {license_spdx!r}: "
            "NC, ND, proprietary, and unknown licenses are blocked"
        )

    if lowered not in _ALLOWED_EXACT:
        raise ValidationError(
            f"Unrecognized or disallowed document license {license_spdx!r}: "
            "use an approved open license (MIT, Apache-2.0, CC-BY-4.0, CC-BY-SA-4.0, BSD-3-Clause)"
        )

    return cleaned
