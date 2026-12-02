"""Five independent random streams per seed (plan section 4.3).

A shared seed number alone does not make runs comparable: if all agents draw from one stream, two
policies consume different numbers of draws from the first tick on. Each phase therefore owns a stream.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STREAM_NAMES = ("env", "animal", "arrival", "poacher", "ranger")


@dataclass
class Streams:
    env: np.random.Generator
    animal: np.random.Generator
    arrival: np.random.Generator
    poacher: np.random.Generator
    ranger: np.random.Generator


def make_streams(seed: int) -> Streams:
    """Spawn the five generators from SeedSequence(seed) in the fixed order of STREAM_NAMES."""
    children = np.random.SeedSequence(seed).spawn(len(STREAM_NAMES))
    gens = [np.random.default_rng(c) for c in children]
    return Streams(**dict(zip(STREAM_NAMES, gens)))
