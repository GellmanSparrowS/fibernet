# SPDX-License-Identifier: MIT
"""Compatibility entry point for the installed four-terminal example."""
from fibernet.examples.tet4_four_terminal_mechanoelectric import main, model, readout, run

__all__ = ["main", "model", "readout", "run"]


if __name__ == "__main__":
    main()
