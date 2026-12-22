"""Deterministic seed derivation."""
from __future__ import annotations

import hashlib
import json


def seed_for(seed: int, *labels: object) -> int:
    # Stable across Python processes, and unrelated to hash randomization.
    raw = json.dumps([seed, *labels], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
