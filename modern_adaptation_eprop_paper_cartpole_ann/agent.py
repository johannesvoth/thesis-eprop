"""ANN baseline for LunarLander-v3"""

import math
import torch
import torch.nn as nn


class ANNAgent(nn.Module):
    def __init__(
        self,
        obs_dim,
        n_actions,
        n_hidden=64,
        n_rec=400,
        rnn_type="lstm",
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.n_hidden = n_hidden
        self.n_rec = n_rec
        self.rnn_type = rnn_type.lower()

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, n_hidden),
            nn.ReLU(),
        )

        if self.rnn_type == "lstm":
            self.rnn_cell = nn.LSTMCell(n_hidden, n_rec)
        elif self.rnn_type == "gru":
            self.rnn_cell = nn.GRUCell(n_hidden, n_rec)
        elif self.rnn_type == "rnn":
            self.rnn_cell = nn.RNNCell(n_hidden, n_rec, nonlinearity="tanh")
        else:
            raise ValueError(
                f"unknown rnn_type={rnn_type!r}; choose lstm | gru | rnn"
            )

        self.policy_head = nn.Linear(n_rec, n_actions)
        self.baseline_head = nn.Linear(n_rec, 1)

        nn.init.normal_(self.policy_head.weight, std=1.0 / math.sqrt(n_rec))
        nn.init.zeros_(self.policy_head.bias)
        nn.init.normal_(self.baseline_head.weight, std=1.0 / math.sqrt(n_rec))
        nn.init.zeros_(self.baseline_head.bias)

    # ------------------------------------------------------------------ state

    def initial_state(self, batch_size, device):
        h = torch.zeros(batch_size, self.n_rec, device=device)
        if self.rnn_type == "lstm":
            c = torch.zeros(batch_size, self.n_rec, device=device)
            return (h, c)
        return h

    def _apply_reset(self, state, reset):
        keep = (1.0 - (reset > 0.5).to(torch.float32)).unsqueeze(-1)
        if self.rnn_type == "lstm":
            h, c = state
            return (h * keep, c * keep)
        return state * keep

    def _step_cell(self, x, state):
        if self.rnn_type == "lstm":
            h, c = self.rnn_cell(x, state)
            return h, (h, c)
        h = self.rnn_cell(x, state)
        return h, h

    # ------------------------------------------------------------------ unroll

    def unroll(self, obs_seq, reset_seq, state):
        """Run the network forward over T env steps."""
        T = obs_seq.shape[0]
        h_list = []

        for t in range(T):
            state = self._apply_reset(state, reset_seq[t])
            x = self.encoder(obs_seq[t])
            out, state = self._step_cell(x, state)
            h_list.append(out)

        h_seq = torch.stack(h_list, 0)  # (T, B, n_rec)

        policy_logits = self.policy_head(h_seq)
        baseline = self.baseline_head(h_seq).squeeze(-1)

        return policy_logits, baseline, state, {"h": h_seq}

    @torch.no_grad()
    def step(self, obs, reset, state):
        logits, value, new_state, _ = self.unroll(
            obs.unsqueeze(0), reset.unsqueeze(0), state
        )
        return logits[0], value[0], new_state
