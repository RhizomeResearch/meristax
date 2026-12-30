"""Canonical JSON identifiers shared by JAX-free input contracts."""

import hashlib
import json
from collections.abc import Mapping
from typing import Any


def fingerprint(payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return f"sha256:{hashlib.sha256(data.encode()).hexdigest()}"
