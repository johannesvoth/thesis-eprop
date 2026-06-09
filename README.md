# thesis-eprop

Code for a bachelor thesis. Both agent families use the same
A2C training loop, hyperparameters (where not spiking-specific), checkpoint format, and
TensorBoard logging so learning curves are directly comparable.

The implementation is a PyTorch port of the e-prop agent from
[Bellec et al., 2020](https://www.nature.com/articles/s41467-020-17236-y).

## Repository layout

| Directory | Task | Agent |
|---|---|---|
| `modern_adaptation_eprop_paper_cartpole/` | CartPole-v1 | Spiking (e-prop) |
| `modern_adaptation_eprop_paper_cartpole_ann/` | CartPole-v1 | ANN (LSTM baseline) |
| `modern_adaptation_eprop_paper_lunar/` | LunarLander-v3 | Spiking (e-prop) |
| `modern_adaptation_eprop_paper_lunar_ann/` | LunarLander-v3 | ANN (LSTM baseline) |

Each subdirectory is a self-contained experiment package with `train.py`, `play.py`,
`export_logs.py`, and `requirements.txt`.

## Setup

Python 3.11 or newer.

```bash
git clone https://github.com/johannesvoth/thesis-eprop.git
cd thesis-eprop

python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

Install dependencies for the experiment you want to run:

```bash
# CartPole (spiking or ANN)
pip install -r modern_adaptation_eprop_paper_cartpole/requirements.txt

# LunarLander (spiking or ANN; needs box2d)
pip install -r modern_adaptation_eprop_paper_lunar/requirements.txt
```

LunarLander on Linux may also need `sudo apt install swig python3-dev`. Optional:
`ffmpeg` for saving replay videos with `play.py --video-dir`.

## Training

`cd` into the experiment directory, then run `train.py`. Hyperparameter defaults are
written to each run's `config.json` so checkpoints can be replayed or resumed without
manual reconfiguration.

```bash
# CartPole spiking
cd modern_adaptation_eprop_paper_cartpole
python train.py

# CartPole ANN baseline
cd ../modern_adaptation_eprop_paper_cartpole_ann
python train.py

# LunarLander spiking (long runs; resume from checkpoints)
cd ../modern_adaptation_eprop_paper_lunar
python train.py --total-env-frames 800000000

# LunarLander ANN baseline
cd ../modern_adaptation_eprop_paper_lunar_ann
python train.py --total-env-frames 800000000
```

Resume from a checkpoint or run directory:

```bash
python train.py --restore-from runs/<task>/<timestamp> --total-env-frames 800000000
```

Monitor with TensorBoard:

```bash
tensorboard --logdir runs/
```

Logged scalars include `rl/episode_return`, `rl/episode_length`, `rl/fps`, and the
individual loss terms.

## Replay and export

```bash
# Watch a trained agent (latest checkpoint in runs/)
python play.py

# Specific checkpoint
python play.py --checkpoint runs/<task>/<ts>/checkpoint_<frames>.pt -n 5

# TensorBoard logs -> CSV + plots
python export_logs.py

# Merge multiple runs (e.g. initial + resumed training)
python export_logs.py \
  --run-dir runs/<task>/<ts1> \
  --run-dir runs/<task>/<ts2> \
  --out-dir exported_full \
  --smooth 25
```

## Spiking vs ANN

The spiking agents use a LIF input encoder, an adaptive LIF recurrent core with e-prop,
and an exponential readout filter. The ANN baselines replace those with a ReLU encoder
and an LSTM (or `--rnn-type gru` / `rnn`), but keep the same env, A2C loop, optimizer,
and policy/value heads. Spiking-specific regularizers (firing-rate target, voltage
penalties, supersampling) are absent in the ANN code.

Full flag lists: `python train.py --help` in any experiment directory.

Original TensorFlow implementation:
<https://github.com/IGITUGraz/eligibility_propagation>
