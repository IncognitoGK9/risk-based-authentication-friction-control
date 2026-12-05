# Friction Control for Risk-Based Authentication: The Price of the Guarantee in Poisoned Events

Code and results for the paper. Author: Zablon Ombiro, Strathmore University.

**What the paper shows.** Holding the share of legitimate logins that are challenged ("friction") at a target is easy, and several simple rules do it. The guarantee has a price in poisoned events: a rule that holds friction must raise its threshold after challenged logins that turn out to be legitimate, and an adversary who owns a few accounts can supply them (a *threshold-inflation attack*). The number of events needed is about alpha times the memory of the rule (11 for ACI, 25 for a 500-score rolling window at alpha = 0.05). Ordinary logins push the threshold the other way (the *mirror attack*). The paper measures both with poisoned logins generated from real account histories, and describes *bounded adaptive step-up* (BAS), an anti-windup controller with a per-account cap and an audit identity, together with its costs and limits. No real attack traffic was used.

## Layout
| Folder | Content |
|---|---|
| `src/` | data preparation (`extract_rba.py`, `feats.py`), scorers (`train.py`), rules, attack and BAS (`ctrl.py`, `poison.py`, `experiments.py`, `robustness.py`, `card.py`), checks (`theory_checks.py`, `realism.py`, `burnin.py`, `compare.py`), figures (`make_figures.py`) |
| `results/` | result files behind every table of the paper |
| `figures/` | Figures 1-4 |
| `data/` | download script and notes; the data sets themselves are not stored here |

## Reproduce
    bash run.sh
The script shows `[step k/15]` with timing, keeps a Mac awake, stops at the first error and, when run again, skips the steps already finished (`--from N` starts at step N, `--fresh` redoes everything). It downloads the two public data sets (1.1 GB and 150 MB), builds the features, trains five scorers with three seeds, runs all experiments and compares the outcome with `results/`. Allow about an hour on a laptop after the download, CPU only; `compare.py` checks the re-run against `results/` with tolerances taken from the seed variation of the learned scorers.

## Data
Login Data Set for Risk-Based Authentication (Wiefling et al., CC BY 4.0; feature values are synthetic) and the ULB credit-card fraud data (Database Contents License). See `data/README.md`.

## Licence
MIT for the code (see `LICENSE`). The figures in `figures/` are licensed CC BY 4.0.
