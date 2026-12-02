# neural-committee-bandit

Reproduction and extension of NeuralBandit (Allesiardo, Féraud, Bouneffouf, "A Neural Networks Committee for the Contextual Bandit Problem", ICONIP 2014).

The updated version trains the committee's networks with cross-entropy, Leaky ReLU and Adam instead of squared error, sigmoid and SGD. On Forest Cover Type with a label drift at step 500k, this roughly halves NB2's recovery time (166k to 80k steps).

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Download `covtype.data.gz` from https://archive.ics.uci.edu/dataset/31/covertype and put it in `data/`. Then:

```
python ncb/data.py
```

This writes `data/covtype_binned.npz` (94 binary features, stored as the 12 active indices per row).

## Running

One run:

```
python -m ncb.run --algo nb2 --T 1000000 --seed 0 --no_iw
python -m ncb.run --algo nb2 --T 1000000 --seed 0 --no_iw --opt adam --loss ce --act leaky
```

Options: `--algo nb1|nb2|nb3|linucb|cts|banditron`, `--opt sgd|adam`, `--loss mse|ce`, `--act sigmoid|leaky`, `--beta` (EXP3 discount, 1.0 = original), `--nb3_feedback played|all`. Each run saves its per-step rewards and config to `results/raw/`.

The batch scripts in `scripts/` run everything in the paper (NB2 ablation, NB3, baselines and baseline tuning), 3 seeds each. The full set takes a few hours on a laptop.

## Reproducing the tables and figures

`results/raw/` already contains every run used in the paper:

```
python -m scripts.analyze
python -m scripts.fig_saturation
```

This prints the result tables and writes the figures to `results/`.

## Layout

```
ncb/data.py        load and binarize Covertype
ncb/nb1.py         one network per arm (SGD/Adam, MSE/CE, sigmoid/Leaky ReLU)
ncb/exp3.py        EXP3 and Discounted EXP3
ncb/nb2.py         committee with one EXP3
ncb/nb3.py         committee with one EXP3 per arm
ncb/baselines.py   LinUCB, CTS, Banditron
ncb/run.py         runs one experiment
scripts/           batch scripts, analysis, figures
results/raw/       raw results (.npz)
```
