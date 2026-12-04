"""Bound the live physics-record heap with one numeric buffer per measured channel."""

import numpy as np


class ArrayTrace:
    """Record independent numeric snapshots in their original shape, dtype and tick order."""

    def __init__(self, capacity, initial_sample):
        if capacity < 1:
            raise ValueError("A trace needs at least its initial observation")
        self._capacity = capacity
        self._next = 0
        self._channels = {}
        for name, value in initial_sample.items():
            first = np.asarray(value)
            if first.dtype.kind not in "biuf":
                raise TypeError(f"Non-numeric physics channel {name}")
            self._channels[name] = np.empty((capacity, *first.shape), dtype=first.dtype)
        self.append(initial_sample)

    def append(self, sample):
        if self._next >= self._capacity:
            raise ValueError("More physics observations than allocated ticks")
        if self._channels.keys() != sample.keys():
            raise ValueError("Physics observation channels changed during the episode")
        for name, channel in self._channels.items():
            channel[self._next] = sample[name]
        self._next += 1

    def as_arrays(self):
        if self._next != self._capacity:
            raise ValueError(f"Incomplete physics trace: recorded {self._next} of {self._capacity} observations")
        return self._channels.copy()
