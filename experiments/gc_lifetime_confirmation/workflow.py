"""Retain the original physical verdict and separately run predeclared replay."""
from . import _reuse

if __name__ == "__main__":
    _reuse.load("workflow").main()
