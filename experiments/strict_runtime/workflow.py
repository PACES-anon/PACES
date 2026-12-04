"""Run the frozen delayed executor and the independent supplemental verifier."""
from . import _reuse

if __name__ == "__main__":
    _reuse.load("workflow").main()
