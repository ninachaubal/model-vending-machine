"""Model Vending Machine (mvm): zero-shot weight synthesis on top of Theta-3B."""

import os

# Disable remote Hugging Face Hub kernel code fetching in transformers >= 5.x unless explicitly overridden.
os.environ.setdefault("USE_HUB_KERNELS", "0")

__version__ = "0.6.0"
