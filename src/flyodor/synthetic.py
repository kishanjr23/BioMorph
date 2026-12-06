"""Controlled synthetic 'gas' worlds with known drift, for adaptation tests (Phase 5) and Experiment 7.

Each familiar or novel class is a prototype in d dimensions plus isotropic noise. Drift is applied as a
time-dependent transform with a KNOWN schedule:  x(t) = gain(t) * scale(t) * (prototype + noise) + offset(t).
Unlike the real dataset, streams here have a true time order, so per-sample test-then-update is valid.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class World:
    prototypes: np.ndarray      # (n_classes, d); the LAST row is the novel class
    noise: float
    direction: np.ndarray       # unit drift direction (d,)
    gain_profile: np.ndarray    # per-feature gain change at full drift (d,)

    @property
    def d(self) -> int:
        return self.prototypes.shape[1]

    @property
    def n_familiar(self) -> int:
        return self.prototypes.shape[0] - 1


def make_world(d: int = 32, n_familiar: int = 3, spread: float = 2.0, noise: float = 0.3, seed: int = 0) -> World:
    rng = np.random.default_rng(seed)
    protos = rng.normal(scale=spread, size=(n_familiar + 1, d))
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    gain = np.zeros(d)
    gain[rng.choice(d, d // 4, replace=False)] = 1.0          # 25% of "sensors" change gain
    return World(protos, noise, direction, gain)


def drift_level(t: np.ndarray, kind: str, t0: float = 0.5) -> np.ndarray:
    """0 -> no drift, 1 -> full drift. t in [0, 1]."""
    t = np.asarray(t, float)
    if kind == "none":
        return np.zeros_like(t)
    if kind == "gradual":
        return t
    if kind == "abrupt":
        return (t >= t0).astype(float)
    raise ValueError(kind)


def sample(world: World, cls: np.ndarray, t: np.ndarray, rng: np.random.Generator, kind: str = "none",
           offset: float = 0.0, gain: float = 0.0, scale: float = 0.0, t0: float = 0.5) -> np.ndarray:
    """Draw one sample per (class, time). offset: shift along world.direction (in units of sqrt(d));
    gain: relative gain change on the affected sensors; scale: global multiplicative change."""
    cls, t = np.asarray(cls), np.asarray(t, float)
    lvl = drift_level(t, kind, t0)[:, None]
    base = world.prototypes[cls] + world.noise * rng.normal(size=(len(cls), world.d))
    g = 1.0 + gain * lvl * world.gain_profile[None, :]
    s = 1.0 + scale * lvl
    return s * g * base + offset * np.sqrt(world.d) * lvl * world.direction[None, :]


def stream(world: World, n: int, rng: np.random.Generator, novel_frac: float = 0.0,
           familiar: tuple[int, ...] | None = None, kind: str = "none", **drift):
    """A time-ordered stream: returns (X, cls, t). Novel class index = world.n_familiar."""
    familiar = tuple(range(world.n_familiar)) if familiar is None else familiar
    t = np.linspace(0.0, 1.0, n)
    is_novel = rng.random(n) < novel_frac
    cls = np.where(is_novel, world.n_familiar, rng.choice(familiar, size=n))
    return sample(world, cls, t, rng, kind=kind, **drift), cls, t
