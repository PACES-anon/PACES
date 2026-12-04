"""Run the same hold-tail diagnostic with the numeric physics recorder."""
from unittest.mock import patch

from experiments.piper_gate import interleaved
from .confirm import ArrayController
from .diagnose import main


if __name__ == '__main__':
    with patch.object(interleaved, 'Controller', ArrayController):
        main()
