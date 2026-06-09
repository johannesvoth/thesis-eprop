"""A2C training for the spiking e-prop agent on LunarLander-v3."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter

from agent import SpikingAgent
from utils import detach_state


def parse_args():
    p = argparse.ArgumentParser()
    # training schedule
    p.add_argument("--total-env-frames", type=int, default=int(5e6))
    p.add_argument("--parallel-envs", type=int, default=32)
    p.add_argument("--unroll-length", type=int, default=50)
    p.add_argument("--env-name", type=str, default="CartPole-v1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log-dir", type=str, default="./runs/cartpole_eprop")
    # logging / checkpointing
    p.add_argument("--log-every", type=int, default=int(1e5))
    p.add_argument("--save-every", type=int, default=int(5e5))
    p.add_argument("--restore-from", type=str, default="",
                   help="Path to a checkpoint .pt file, OR a run dir (will pick "
                        "the latest checkpoint inside). Frame counter, optimizer "
                        "state, and agent weights are all restored.")
    # network
    p.add_argument("--n-rec", type=int, default=400)
    p.add_argument("--n-input-units", type=int, default=64)
    p.add_argument("--n-rnn-step-factor", type=int, default=5)
    p.add_argument("--tau", type=float, default=15.0)
    p.add_argument("--tau-readout", type=float, default=2.0)
    p.add_argument("--tau-input", type=float, default=10.0)
    p.add_argument("--tau-adaptation", type=float, default=70.0)
    p.add_argument("--thr", type=float, default=1.0)
    p.add_argument("--thr-input", type=float, default=0.4)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--fraction-adaptive", type=float, default=0.4)
    p.add_argument("--n-refractory", type=int, default=5)
    p.add_argument("--dampening-factor", type=float, default=0.3)
    p.add_argument("--use-eprop", dest="use_eprop", action="store_true", default=True)
    p.add_argument("--no-eprop", dest="use_eprop", action="store_false")
    # optimization
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--adam-epsilon", type=float, default=1.0)
    p.add_argument("--grad-clip", type=float, default=0.0,
                   help="If > 0, global norm clip applied before optimizer.step().")
    # rl
    p.add_argument("--discounting", type=float, default=0.99)
    p.add_argument("--entropy-cost", type=float, default=0.0025)
    p.add_argument("--baseline-cost", type=float, default=1.0)
    p.add_argument("--reward-scale", type=float, default=0.01,
                   help="Multiplier on env rewards. CartPole gives +1 per "
                        "step (undiscounted return up to 500); a 0.01 scale "
                        "keeps the value head outputs O(1) instead of O(100).")
    # spiking regularizers
    p.add_argument("--rate-cost", type=float, default=50.0)
    p.add_argument("--rate-target", type=float, default=0.02)
    p.add_argument("--voltage-cost-rnn", type=float, default=1e-4)
    p.add_argument("--voltage-cost-input", type=float, default=0.5)
    p.add_argument("--voltage-reg-method", type=str, default="avg_time",
                   choices=["avg_time", "avg_all"])
    return p.parse_args()


def make_vec_env(env_name, num_envs, seed):
    def thunk(idx):
        def _make():
            env = gym.make(env_name)
            env.action_space.seed(seed + idx)
            return env
        return _make
    fns = [thunk(i) for i in range(num_envs)]
    # Request SAME_STEP autoreset where available so a terminating step.step()
    try:
        from gymnasium.vector import AutoresetMode
        return gym.vector.SyncVectorEnv(fns, autoreset_mode=AutoresetMode.SAME_STEP)
    except (ImportError, AttributeError, TypeError):
        return gym.vector.SyncVectorEnv(fns)


def voltage_penalty(v, thr, method):
    pos = F.relu(v - thr)
    neg = F.relu(-v - thr)
    if method == "avg_all":
        return (pos.mean(dim=(0, 1)).pow(2).sum()
                + neg.mean(dim=(0, 1)).pow(2).sum())
    return (pos.mean(dim=0).pow(2).mean(dim=0).sum()
            + neg.mean(dim=0).pow(2).mean(dim=0).sum())


def main():
    args = parse_args()
    run_dir = Path(args.log_dir) / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    writer = SummaryWriter(log_dir=str(run_dir))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    envs = make_vec_env(args.env_name, args.parallel_envs, args.seed)
    obs_dim = int(np.prod(envs.single_observation_space.shape))
    n_actions = envs.single_action_space.n

    device = torch.device(args.device)
    agent = SpikingAgent(
        obs_dim=obs_dim,
        n_actions=n_actions,
        n_input_units=args.n_input_units,
        n_rec=args.n_rec,
        n_rnn_step_factor=args.n_rnn_step_factor,
        tau=args.tau,
        tau_readout=args.tau_readout,
        tau_input=args.tau_input,
        tau_adaptation=args.tau_adaptation,
        thr=args.thr,
        thr_input=args.thr_input,
        beta=args.beta,
        fraction_adaptive=args.fraction_adaptive,
        n_refractory=args.n_refractory,
        dampening_factor=args.dampening_factor,
        stop_gradients=args.use_eprop,
    ).to(device)

    optimizer = torch.optim.Adam(
        agent.parameters(), lr=args.learning_rate, eps=args.adam_epsilon
    )

    restored_frames = 0
    if args.restore_from:
        ckpt_path = Path(args.restore_from)
        if ckpt_path.is_dir():
            ckpts = sorted(ckpt_path.glob("checkpoint_*.pt"),
                           key=lambda p: int(p.stem.split("_")[-1]))
            if not ckpts:
                raise FileNotFoundError(f"No checkpoint_*.pt in {ckpt_path}")
            ckpt_path = ckpts[-1]
        blob = torch.load(ckpt_path, map_location=device)
        agent.load_state_dict(blob["agent"])
        optimizer.load_state_dict(blob["optimizer"])
        restored_frames = int(blob.get("total_env_frames", 0))
        print(f"[ restored {ckpt_path} @ {restored_frames} frames ]")

    print(f"[ env={args.env_name} obs_dim={obs_dim} n_actions={n_actions} ]")
    print(f"[ params: {sum(p.numel() for p in agent.parameters())} ]")
    print(f"[ run dir: {run_dir} ]")

    obs_np, _ = envs.reset(seed=args.seed)
    obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    state = agent.initial_state(args.parallel_envs, device)
    prev_done = torch.zeros(args.parallel_envs, device=device)

    total_env_frames = restored_frames
    last_log_frames = restored_frames
    last_save_frames = restored_frames
    episode_returns_buf = []
    episode_lengths_buf = []
    cur_return = np.zeros(args.parallel_envs)
    cur_length = np.zeros(args.parallel_envs, dtype=np.int64)

    t0 = time.time()

    while total_env_frames < args.total_env_frames:
        # ---------------- rollout (no grad) ----------------
        obs_list, action_list, reward_list, done_list, prev_done_list = [], [], [], [], []
        rollout_initial_state = state

        for _ in range(args.unroll_length):
            obs_list.append(obs)
            prev_done_list.append(prev_done)

            logits, _value, state = agent.step(obs, prev_done, state)
            probs = torch.softmax(logits, dim=-1)
            action = torch.multinomial(probs, num_samples=1).squeeze(-1)

            action_np = action.cpu().numpy()
            next_obs_np, reward_np, terminated, truncated, _info = envs.step(action_np)
            done_np = np.logical_or(terminated, truncated).astype(np.float32)

            action_list.append(action)
            reward_list.append(
                torch.as_tensor(reward_np * args.reward_scale,
                                dtype=torch.float32, device=device)
            )
            done_list.append(torch.as_tensor(done_np, dtype=torch.float32, device=device))

            cur_return += reward_np
            cur_length += 1
            for env_idx in range(args.parallel_envs):
                if done_np[env_idx]:
                    episode_returns_buf.append(float(cur_return[env_idx]))
                    episode_lengths_buf.append(int(cur_length[env_idx]))
                    cur_return[env_idx] = 0.0
                    cur_length[env_idx] = 0

            obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            prev_done = torch.as_tensor(done_np, dtype=torch.float32, device=device)
            total_env_frames += args.parallel_envs

        # Bootstrap V(s_T) for the final state, using the live (post-rollout)
        # agent state and the live obs/done at the unroll boundary.
        with torch.no_grad():
            _bl, bootstrap_value, _ = agent.step(obs, prev_done, state)

        # ---------------- learning forward (with grad) ----------------
        obs_seq = torch.stack(obs_list, 0)
        action_seq = torch.stack(action_list, 0)
        reward_seq = torch.stack(reward_list, 0)
        done_seq = torch.stack(done_list, 0)
        prev_done_seq = torch.stack(prev_done_list, 0)

        logits_seq, values_seq, _final_learn_state, info = agent.unroll(
            obs_seq, prev_done_seq, rollout_initial_state
        )

        # n-step returns (scan, reversed)
        with torch.no_grad():
            returns = torch.empty_like(values_seq)
            R = bootstrap_value
            for t in reversed(range(args.unroll_length)):
                R = reward_seq[t] + args.discounting * (1.0 - done_seq[t]) * R
                returns[t] = R

        advantage = (returns - values_seq).detach()

        log_probs = F.log_softmax(logits_seq, dim=-1)
        action_log_probs = log_probs.gather(-1, action_seq.unsqueeze(-1)).squeeze(-1)
        pg_loss = -(action_log_probs * advantage).sum(0).mean()

        value_loss = 0.5 * (returns - values_seq).pow(2).sum(0).mean()

        probs = torch.softmax(logits_seq, dim=-1)
        entropy = -(probs * log_probs).sum(-1)
        entropy_loss = -entropy.sum(0).mean()

        # rate regularization on the ALIF
        alif_z = info["alif_z"]
        per_neuron_rate = alif_z.mean(dim=(0, 1))
        rate_loss = (per_neuron_rate - args.rate_target).pow(2).sum()

        # voltage regularization: ALIF uses dynamic threshold thr + b*beta;
        # input layer uses fixed thr_input.
        adaptive_thr = args.thr + agent.alif.beta * info["alif_b"]
        v_pos = F.relu(info["alif_v"] - adaptive_thr)
        v_neg = F.relu(-info["alif_v"] - adaptive_thr)
        voltage_reg_rnn = (v_pos.pow(2).mean(dim=1).sum()
                           + v_neg.pow(2).mean(dim=1).sum())

        voltage_reg_input = voltage_penalty(
            info["input_v"], args.thr_input, args.voltage_reg_method
        )

        reg_loss = (
            args.rate_cost * rate_loss
            + args.voltage_cost_rnn * voltage_reg_rnn
            + args.voltage_cost_input * voltage_reg_input
        )
        total_loss = (
            pg_loss
            + args.baseline_cost * value_loss
            + args.entropy_cost * entropy_loss
            + reg_loss
        )

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(agent.parameters(), args.grad_clip)
        optimizer.step()

        state = detach_state(state)

        # ---------------- logging ----------------
        if total_env_frames - last_log_frames >= args.log_every:
            last_log_frames = total_env_frames
            fps = total_env_frames / max(time.time() - t0, 1e-6)
            mean_ret = float(np.mean(episode_returns_buf)) if episode_returns_buf else math.nan
            std_ret = float(np.std(episode_returns_buf)) if episode_returns_buf else 0.0
            mean_len = float(np.mean(episode_lengths_buf)) if episode_lengths_buf else math.nan

            print(
                f"[ {total_env_frames / 1e6:.3f}M frames ] "
                f"fps={fps:.0f}  "
                f"ret={mean_ret:.2f}+-{std_ret:.2f}  "
                f"len={mean_len:.0f}  "
                f"alif_rate={per_neuron_rate.mean().item():.3f}"
            )
            print(
                f"   pg={pg_loss.item():.3f}  v={value_loss.item():.3f}  "
                f"H={entropy_loss.item():.3f}  rate={rate_loss.item():.3f}  "
                f"vR={voltage_reg_rnn.item():.3f}  vI={voltage_reg_input.item():.3f}"
            )

            writer.add_scalar("rl/episode_return", mean_ret, total_env_frames)
            writer.add_scalar("rl/episode_length", mean_len, total_env_frames)
            writer.add_scalar("rl/fps", fps, total_env_frames)
            writer.add_scalar("loss/pg", pg_loss.item(), total_env_frames)
            writer.add_scalar("loss/value", value_loss.item(), total_env_frames)
            writer.add_scalar("loss/entropy", entropy_loss.item(), total_env_frames)
            writer.add_scalar("loss/rate", rate_loss.item(), total_env_frames)
            writer.add_scalar("loss/v_reg_rnn", voltage_reg_rnn.item(), total_env_frames)
            writer.add_scalar("loss/v_reg_input", voltage_reg_input.item(), total_env_frames)
            writer.add_scalar("rates/alif_mean", per_neuron_rate.mean().item(), total_env_frames)
            writer.add_scalar("rates/input_mean", info["input_z"].mean().item(),
                              total_env_frames)

            episode_returns_buf.clear()
            episode_lengths_buf.clear()

        if total_env_frames - last_save_frames >= args.save_every:
            last_save_frames = total_env_frames
            ckpt = run_dir / f"checkpoint_{total_env_frames}.pt"
            torch.save(
                {
                    "agent": agent.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "total_env_frames": total_env_frames,
                    "config": vars(args),
                },
                ckpt,
            )
            print(f"[ saved {ckpt} ]")

    envs.close()
    writer.close()


if __name__ == "__main__":
    main()
