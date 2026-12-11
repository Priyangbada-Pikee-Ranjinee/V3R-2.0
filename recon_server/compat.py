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


def install_solv3r_directml_patch() -> bool:
    """Replace Solv3RNetwork.view_tokens with a version that never builds an empty tensor.

    Streaming encodes one view at a time (S = 1), and the original builds the non-reference
    camera tokens with expand(1, S - 1, ...), a zero-size tensor that DirectML rejects in
    torch.cat ("RuntimeError: The parameter is incorrect"). The replacement returns the same
    values (tests/test_solv3r_runner.py checks it) on every device. Returns True if patched.
    """
    try:
        import torch
        from solv3r.network.network import Solv3RNetwork
    except ImportError:
        return False
    if getattr(Solv3RNetwork.view_tokens, "_v3r_patched", False):
        return True

    def view_tokens(self: object, S: int, reference_first: bool = True) -> object:
        camera = self.camera_token  # type: ignore[attr-defined]  # (1, 2, 1, C): reference, other
        registers = self.register_token  # type: ignore[attr-defined]  # (1, 1, R, C)
        reg = registers[0].repeat(S, 1, 1)
        cam = camera[0, 1].unsqueeze(0).repeat(S, 1, 1)
        if reference_first:
            first = camera[0, 0].unsqueeze(0)
            cam = first if S == 1 else torch.cat([first, cam[1:]], dim=0)
        return torch.cat([cam, reg], dim=1)

    view_tokens._v3r_patched = True  # type: ignore[attr-defined]
    view_tokens._v3r_original = Solv3RNetwork.view_tokens  # type: ignore[attr-defined]
    Solv3RNetwork.view_tokens = view_tokens  # type: ignore[method-assign]
    return True
