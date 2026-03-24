"""Deprecated entrypoint kept for backward compatibility.

This script was historically used for adversarial training experiments.
Use scripts/check_robust.py for current training + robustness workflow.
"""

from check_robust import main


if __name__ == "__main__":
    main()
