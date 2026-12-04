"""Eight registered development starts and six counterbalanced passes."""
from . import _reuse

if __name__ == "__main__":
    _reuse.load("development", _reuse.PRIOR).main()
