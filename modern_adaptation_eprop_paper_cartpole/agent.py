"""SpikingAgent: LIF input encoder -> ALIF recurrent core -> linear heads.

Structurally a one-to-one mirror of the original `SpikingAgent` in
`spiking_agent.py`. The only architectural difference is that the spiking
convolutional torso (which made sense for 84x84 frames) is replaced by a
small LIF layer suitable for the 8-D LunarLander state vector. Everything
downstream (supersampling, ALIF with reset, exponential readout subsampled
once per env step) is preserved.
"""

import math

import torch
import torch.nn as nn

from lif_neurons import LIFInputCell, ALIFCell
from utils import exp_convolve


class SpikingAgent(nn.Module):
    def __init__(
        self,
        obs_dim,
        n_actions,
        n_input_units=64,
        n_rec=400,
        n_rnn_step_factor=5,
        tau=15.0,
        tau_readout=2.0,
        tau_input=10.0,
        tau_adaptation=70.0,
        thr=1.0,
        thr_input=0.4,
        beta=0.1,
        fraction_adaptive=0.4,
        n_refractory=5,
        dampening_factor=0.3,
        stop_gradients=True,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.n_input_units = n_input_units
        self.n_rec = n_rec
        self.n_rnn_step_factor = int(n_rnn_step_factor)
        self.thr = float(thr)
        self.thr_input = float(thr_input)
        self.decay_readout = math.exp(-1.0 / tau_readout)

        n_regular = int(n_rec * (1.0 - fraction_adaptive))
        n_adaptive = n_rec - n_regular
        beta_vec = torch.cat(
            [torch.zeros(n_regular), torch.full((n_adaptive,), float(beta))]
        )

        self.input_cell = LIFInputCell(
            n_in=obs_dim,
            n_units=n_input_units,
            tau=tau_input,
            thr=thr_input,
            dampening_factor=dampening_factor,
        )
        self.alif = ALIFCell(
            n_in=n_input_units,
            n_rec=n_rec,
            tau=tau,
            thr=thr,
            tau_adaptation=tau_adaptation,
            beta=beta_vec,
            n_refractory=n_refractory,
            dampening_factor=dampening_factor,
            stop_gradients=stop_gradients,
        )
        self.policy_head = nn.Linear(n_rec, n_actions)
        self.baseline_head = nn.Linear(n_rec, 1)
        nn.init.normal_(self.policy_head.weight, std=1.0 / math.sqrt(n_rec))
        nn.init.zeros_(self.policy_head.bias)
        nn.init.normal_(self.baseline_head.weight, std=1.0 / math.sqrt(n_rec))
        nn.init.zeros_(self.baseline_head.bias)

    def initial_state(self, batch_size, device):
        input_state = self.input_cell.zero_state(batch_size, device)
        alif_state = self.alif.zero_state(batch_size, device)
        head_state = (
            torch.zeros(batch_size, self.n_actions, device=device),
            torch.zeros(batch_size, 1, device=device),
        )
        return (input_state, alif_state, head_state)

    def unroll(self, obs_seq, reset_seq, state):
        """Run the network forward over T env steps.

        Args:
            obs_seq:   (T, B, obs_dim)
            reset_seq: (T, B) - 1.0 wherever the agent state should be
                       reset BEFORE consuming the corresponding obs (i.e.
                       the previous env step ended an episode).
            state:     agent state from the previous call (or `initial_state`).

        Returns:
            policy_logits: (T, B, n_actions)  -- one per env step
            baseline:      (T, B)             -- one per env step
            new_state:     agent state after the unroll
            info:          dict of internal traces for regularization
        """
        T, B = obs_seq.shape[0], obs_seq.shape[1]
        nsf = self.n_rnn_step_factor

        input_state, alif_state, head_state = state

        input_z_list = []
        input_v_list = []
        alif_z_list = []
        alif_v_list = []
        alif_b_list = []

        for t in range(T):
            obs_t = obs_seq[t]
            reset_t = reset_seq[t]
            # Hold the observation across nsf RNN sub-steps. Same convention
            # as the original code which `tf.tile`s both inputs and dones
            # across the supersampling dimension before feeding the ALIF.
            for _ in range(nsf):
                z_in, input_state = self.input_cell(obs_t, input_state)
                z_alif, alif_state = self.alif(z_in, alif_state, reset=reset_t)
                input_z_list.append(z_in)
                input_v_list.append(input_state)
                alif_z_list.append(z_alif)
                alif_v_list.append(alif_state[0])
                alif_b_list.append(alif_state[1])

        # (T*nsf, B, *)
        input_z = torch.stack(input_z_list, 0)
        input_v = torch.stack(input_v_list, 0)
        alif_z = torch.stack(alif_z_list, 0)
        alif_v = torch.stack(alif_v_list, 0)
        alif_b = torch.stack(alif_b_list, 0)

        # Linear readouts at every sub-step, exp-filtered along sub-step
        # axis, then subsampled to one value per env step (the last of each
        # nsf chunk), matching `self.n_rnn_step_factor - 1::nsf` in the
        # original.
        policy_raw = self.policy_head(alif_z)
        baseline_raw = self.baseline_head(alif_z)

        policy_filt = exp_convolve(policy_raw, self.decay_readout, init=head_state[0])
        baseline_filt = exp_convolve(baseline_raw, self.decay_readout, init=head_state[1])

        policy_logits = policy_filt[nsf - 1::nsf]
        baseline = baseline_filt[nsf - 1::nsf].squeeze(-1)

        new_head_state = (policy_filt[-1], baseline_filt[-1])
        new_state = (input_state, alif_state, new_head_state)

        info = {
            "input_z": input_z,
            "input_v": input_v,
            "alif_z": alif_z,
            "alif_v": alif_v,
            "alif_b": alif_b,
        }
        return policy_logits, baseline, new_state, info

    @torch.no_grad()
    def step(self, obs, reset, state):
        """Single-step convenience wrapper used during rollouts."""
        logits, value, new_state, _ = self.unroll(
            obs.unsqueeze(0), reset.unsqueeze(0), state
        )
        return logits[0], value[0], new_state
