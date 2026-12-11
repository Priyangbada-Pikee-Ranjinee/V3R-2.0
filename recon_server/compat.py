"""Compatibility shims so Deja View imports on torch 2.4.1, the version torch-directml requires.

Deja View imports torch.nn.attention.flex_attention (added in torch 2.5) at module load, but
only calls it when a block mask is passed, and its inference path never builds one (checked in
dvlt/model_components/layers/attention.py; see docs/DECISIONS.md D-012). The shim makes the
import succeed and fails loudly if the function is ever called. This module does NOT change math.
"""

from __future__ import annotations

import importlib.util
import sys
import types


def install_flex_attention_shim() -> bool:
    """Register a stub flex_attention module when torch lacks it; return True if installed."""
    if importlib.util.find_spec("torch.nn.attention") is None:
        return False
    try:
        found = importlib.util.find_spec("torch.nn.attention.flex_attention") is not None
    except ModuleNotFoundError:
        found = False
    if found:
        return False
    module = types.ModuleType("torch.nn.attention.flex_attention")

    def flex_attention(*_args: object, **_kwargs: object) -> object:
        raise NotImplementedError("flex_attention needs torch>=2.5; Deja View inference should never call it")

    module.flex_attention = flex_attention  # type: ignore[attr-defined]
    sys.modules[module.__name__] = module
    return True
