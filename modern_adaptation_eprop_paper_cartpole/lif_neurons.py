"""LIF / ALIF spiking neuron cells with surrogate-gradient and e-prop."""

import math

import torch
import torch.nn as nn


class SpikeFunction(torch.autograd.Function):
    """step with a triangular surrogate gradient."""

    @staticmethod
    def forward(ctx, v_scaled, dampening_factor):
        ctx.save_for_backward(v_scaled)
        ctx.dampening_factor = float(dampening_factor)
        return (v_scaled > 0).to(v_scaled.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        v_scaled, = ctx.saved_tensors
        dz_dv = torch.clamp(1.0 - v_scaled.abs(), min=0.0) * ctx.dampening_factor
        return grad_output * dz_dv, None


def spike_fn(v_scaled, dampening_factor=0.3):
    return SpikeFunction.apply(v_scaled, dampening_factor)


class LIFInputCell(nn.Module):
    """LIF layer mapping a continuous state vector to spikes."""

    def __init__(self, n_in, n_units, tau=10.0, thr=0.4, dampening_factor=0.3):
        super().__init__()
        self.n_in = n_in
        self.n_units = n_units
        self.thr = float(thr)
        self.decay = math.exp(-1.0 / tau)
        self.dampening_factor = float(dampening_factor)
        self.linear = nn.Linear(n_in, n_units, bias=True)
        nn.init.normal_(self.linear.weight, std=1.0 / math.sqrt(n_in))
        nn.init.zeros_(self.linear.bias)

    def zero_state(self, batch_size, device):
        return torch.zeros(batch_size, self.n_units, device=device)

    def forward(self, x, state):
        v = state
        i = self.linear(x)
        old_z = spike_fn((v - self.thr) / self.thr, self.dampening_factor)
        new_v = self.decay * v + i - old_z * self.thr
        new_z = spike_fn((new_v - self.thr) / self.thr, self.dampening_factor)
        return new_z, new_v


class ALIFCell(nn.Module):
    """Adaptive LIF cell with e-prop and optional state reset.

    State is a 4-tuple (v, b, z, r):
      v - membrane voltage           (B, n_rec)
      b - adaptation variable        (B, n_rec)
      z - last emitted spike         (B, n_rec)
      r - refractory countdown       (B, n_rec)

    """

    def __init__(
        self,
        n_in,
        n_rec,
        tau=20.0,
        thr=1.0,
        tau_adaptation=200.0,
        beta=None,
        n_refractory=5,
        dampening_factor=0.3,
        stop_gradients=True,
        dt=1.0,
    ):
        super().__init__()
        self.n_in = n_in
        self.n_rec = n_rec
        self.thr = float(thr)
        self.dt = float(dt)
        self.decay = math.exp(-self.dt / tau)
        self.decay_b = math.exp(-self.dt / tau_adaptation)
        self.n_refractory = int(n_refractory)
        self.dampening_factor = float(dampening_factor)
        self.stop_gradients = bool(stop_gradients)

        if beta is None:
            beta_t = torch.zeros(n_rec)
        elif isinstance(beta, torch.Tensor):
            beta_t = beta.to(torch.float32).clone()
        else:
            beta_t = torch.full((n_rec,), float(beta))
        self.register_buffer("beta", beta_t)

        w_in = torch.randn(n_in, n_rec) / math.sqrt(n_in)
        w_rec = torch.randn(n_rec, n_rec) / math.sqrt(n_rec)
        self.w_in = nn.Parameter(w_in)
        self.w_rec = nn.Parameter(w_rec)
        self.register_buffer("rec_mask", 1.0 - torch.eye(n_rec))

    def zero_state(self, batch_size, device):
        z = torch.zeros(batch_size, self.n_rec, device=device)
        return (z.clone(), z.clone(), z.clone(), z.clone())

    @staticmethod
    def _apply_reset(state, reset):
        if reset is None:
            return state
        keep = (1.0 - (reset > 0.5).to(state[0].dtype)).unsqueeze(-1)
        return tuple(s * keep for s in state)

    def forward(self, inputs, state, reset=None):
        state = self._apply_reset(state, reset)
        v, b, z_prev, r = state

        is_refractory = (r > 0.1).to(v.dtype)
        z_for_rec = z_prev.detach() if self.stop_gradients else z_prev

        new_b = self.decay_b * b + z_prev

        w_rec_eff = self.w_rec * self.rec_mask
        i_t = inputs @ self.w_in + z_for_rec @ w_rec_eff
        i_reset = z_for_rec * self.thr * self.dt
        new_v = self.decay * v + i_t - i_reset

        adaptive_thr = self.thr + new_b * self.beta
        v_scaled = (new_v - adaptive_thr) / self.thr
        spike = spike_fn(v_scaled, self.dampening_factor) / self.dt
        new_z = spike * (1.0 - is_refractory)

        new_r = torch.clamp(
            r + self.n_refractory * new_z - 1.0, min=0.0, max=float(self.n_refractory)
        ).detach()

        return new_z, (new_v, new_b, new_z, new_r)
