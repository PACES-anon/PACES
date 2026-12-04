"""Portable binary64 snapshots of all shared constrained planning inputs."""

from dataclasses import fields

import numpy as np

from . import flight, scout
from .common import Case


def live_cases():
    return [(module, case) for module in (flight, scout) for case in module.cases()]


def save(path, cases):
    arrays = {}
    for name, module in (("flight", flight), ("scout", scout)):
        subset = [c for owner, c in cases if owner is module]
        for field in fields(Case):
            values = [getattr(c, field.name) for c in subset]
            arrays[f"{name}_{field.name}"] = np.asarray(values)
    np.savez_compressed(path, **arrays)


def load(path):
    cases = []
    with np.load(path, allow_pickle=False) as data:
        for name, module in (("flight", flight), ("scout", scout)):
            values = {f.name: data[f"{name}_{f.name}"] for f in fields(Case)}
            for i in range(len(values["name"])):
                case = {k: a[i].item() if a[i].ndim == 0 else a[i] for k, a in values.items()}
                cases.append((module, Case(**case)))
    return cases
