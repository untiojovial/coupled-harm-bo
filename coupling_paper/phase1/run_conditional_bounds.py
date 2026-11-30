"""Run phase1/conditional_bounds.py with the pilot inputs at their current location.

conditional_bounds.py is part of the frozen code (study/FROZEN_CODE.sha256) and cannot be edited; its default
path to the exploratory pilot predates the move of the pilot to phase1/pilot/. This wrapper only redirects that
path and then runs the unchanged main().
Usage (from coupling_paper/phase1/):  python run_conditional_bounds.py
"""
from pathlib import Path

import conditional_bounds as cb

cb.SUG = Path(__file__).resolve().parent / "pilot"

if __name__ == "__main__":
    cb.main()
