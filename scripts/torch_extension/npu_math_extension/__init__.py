"""NPU Math Extension package."""
import torch

try:
    from . import _C
except ImportError as e:
    raise ImportError(
        "Cannot import _C. Please make sure the NPU Math Extension is properly installed. "
        "If you built from source, try reinstalling with: pip install -e ."
    ) from e

__version__ = "1.0.0"
