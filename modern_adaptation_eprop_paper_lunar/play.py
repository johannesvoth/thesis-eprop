"""Roll out a trained SpikingAgent checkpoint on LunarLander, live or to mp4."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym

from agent import SpikingAgent


def find_latest_checkpoint(run_dir):
    run_dir = Path(run_dir)
    ckpts = sorted(run_dir.glob("checkpoint_*.pt"),
                   key=lambda p: int(p.stem.split("_")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint_*.pt files in {run_dir}")
    return ckpts[-1]


def latest_run_dir(root):
    root = Path(root)
    candidates = sorted([p for p in root.iterdir() if p.is_dir()])
    if not candidates:
        raise FileNotFoundError(f"No run dirs under {root}")
    return candidates[-1]


def load_agent(checkpoint_path, device):
    """Reconstruct the agent from a checkpoint."""
    blob = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = blob.get("config")
    if cfg is None:
        cfg_path = Path(checkpoint_path).parent / "config.json"
        with open(cfg_path) as f:
            cfg = json.load(f)

    env_name = cfg.get("env_name", "LunarLander-v3")
    probe = gym.make(env_name)
    obs_dim = int(np.prod(probe.observation_space.shape))
    n_actions = int(probe.action_space.n)
    probe.close()

    agent = SpikingAgent(
        obs_dim=obs_dim,
        n_actions=n_actions,
        n_input_units=cfg["n_input_units"],
        n_rec=cfg["n_rec"],
        n_rnn_step_factor=cfg["n_rnn_step_factor"],
        tau=cfg["tau"],
        tau_readout=cfg["tau_readout"],
        tau_input=cfg["tau_input"],
        tau_adaptation=cfg["tau_adaptation"],
        thr=cfg["thr"],
        thr_input=cfg["thr_input"],
        beta=cfg["beta"],
        fraction_adaptive=cfg["fraction_adaptive"],
        n_refractory=cfg["n_refractory"],
        dampening_factor=cfg["dampening_factor"],
        stop_gradients=cfg["use_eprop"],
    ).to(device)
    agent.load_state_dict(blob["agent"])
    agent.eval()

    frames = int(blob.get("total_env_frames", 0))
    return agent, cfg, frames, env_name


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="",
                   help="Path to a checkpoint .pt file. If empty, picks the "
                        "latest checkpoint inside the latest run dir.")
    p.add_argument("--runs-root", type=str, default="./runs/lunar_eprop")
    p.add_argument("-n", "--episodes", type=int, default=3)
    p.add_argument("--render-mode", type=str, default="human",
                   choices=["human", "rgb_array", "none"],
                   help="'human' opens a window, 'rgb_array' renders offscreen "
                        "(needed for --video-dir), 'none' skips rendering.")
    p.add_argument("--video-dir", type=str, default="",
                   help="If set, save mp4s here (forces --render-mode rgb_array).")
    p.add_argument("--deterministic", action="store_true",
                   help="argmax action instead of multinomial sampling.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-steps", type=int, default=1500,
                   help="Hard cap per episode in case rollouts hang.")
    p.add_argument("--fps", type=float, default=50.0,
                   help="Sleep so the window plays at this rate. 0 = no sleep.")
    return p.parse_args()


def select_action(logits, deterministic):
    if deterministic:
        return int(torch.argmax(logits, dim=-1).item())
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def play_one_episode(agent, env, device, deterministic, max_steps, fps):
    obs_np, _ = env.reset()
    state = agent.initial_state(1, device)
    prev_done = torch.zeros(1, device=device)

    ret = 0.0
    steps = 0
    sleep_dt = 1.0 / fps if fps and fps > 0 else 0.0

    while True:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        logits, _value, state = agent.step(obs, prev_done, state)
        action = select_action(logits[0], deterministic)

        obs_np, reward, terminated, truncated, _info = env.step(action)
        ret += float(reward)
        steps += 1
        prev_done = torch.zeros(1, device=device)
        if sleep_dt > 0:
            time.sleep(sleep_dt)
        if terminated or truncated or steps >= max_steps:
            return ret, steps


def main():
    args = parse_args()

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_path = find_latest_checkpoint(latest_run_dir(args.runs_root))
    print(f"[ checkpoint: {ckpt_path} ]")

    device = torch.device(args.device)
    agent, cfg, frames, env_name = load_agent(ckpt_path, device)
    print(f"[ frames @ checkpoint: {frames:,} ]")
    print(f"[ env: {env_name}  device: {device}  deterministic: {args.deterministic} ]")

    render_mode = args.render_mode
    video_dir = None
    if args.video_dir:
        render_mode = "rgb_array"
        video_dir = Path(args.video_dir)
        video_dir.mkdir(parents=True, exist_ok=True)

    env_kwargs = {}
    if render_mode != "none":
        env_kwargs["render_mode"] = render_mode
    env = gym.make(env_name, **env_kwargs)
    if video_dir is not None:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(video_dir),
            episode_trigger=lambda i: True,
            name_prefix=f"ckpt_{frames}",
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if hasattr(env.action_space, "seed"):
        env.action_space.seed(args.seed)

    returns = []
    lengths = []
    for ep in range(args.episodes):
        ret, steps = play_one_episode(
            agent, env, device,
            deterministic=args.deterministic,
            max_steps=args.max_steps,
            fps=args.fps if render_mode == "human" else 0.0,
        )
        returns.append(ret)
        lengths.append(steps)
        print(f"  episode {ep + 1:>2}: return={ret:7.2f}  length={steps}")

    env.close()
    print(f"[ mean return over {len(returns)} eps: "
          f"{np.mean(returns):.2f} +- {np.std(returns):.2f} ]")
    if video_dir is not None:
        print(f"[ videos written to {video_dir} ]")


if __name__ == "__main__":
    main()
