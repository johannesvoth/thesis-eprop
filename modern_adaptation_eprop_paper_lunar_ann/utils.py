"""Helpers shared between the agent and the training loop."""

import torch


def exp_convolve(tensor, decay, init=None):
    """Causal exponential filter along the leading (time) axis.

    Matches the scan-based `exp_convolve` from the original codebase:
        y_t = decay * y_{t-1} + (1 - decay) * x_t
    """
    if init is None:
        init = torch.zeros_like(tensor[0])
    out = torch.empty_like(tensor)
    y = init
    one_minus_decay = 1.0 - decay
    for t in range(tensor.size(0)):
        y = decay * y + one_minus_decay * tensor[t]
        out[t] = y
    return out


def detach_state(state):
    """Detach every tensor inside a (possibly nested) tuple/list/dict."""
    if isinstance(state, torch.Tensor):
        return state.detach()
    if isinstance(state, tuple):
        return tuple(detach_state(s) for s in state)
    if isinstance(state, list):
        return [detach_state(s) for s in state]
    if isinstance(state, dict):
        return {k: detach_state(v) for k, v in state.items()}
    return state
