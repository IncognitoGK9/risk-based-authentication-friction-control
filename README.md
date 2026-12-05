# Friction Control for Risk-Based Authentication: The Price of the Guarantee in Poisoned Events

Code, results and figures behind the paper. Author: Zablon Ombiro, Strathmore University (zablon.ombiro@strathmore.edu).

## What this project is about

Risk-based authentication (RBA) decides, for every login, whether to let the user in or to ask for a second factor (a "step-up"). Operators budget for the share of **legitimate** logins that get challenged. We call this share **friction**. A fixed score threshold does not hold friction on target when user behaviour drifts, so online rules re-tune the threshold from feedback on legitimate logins. Adaptive conformal inference (ACI) is the best-known such rule, and it holds friction at the target for any score sequence.

The paper asks what that guarantee costs in security.

**Main findings** (5% friction target, public login data set, 1.1% user sample):

- ACI held friction at 4.95-5.01%. Challenging logins at random gives 5.05%, so friction on target is **no evidence of security**.
- A rule that holds friction must **raise its threshold after challenged logins that prove legitimate**, and an attacker with a few accounts can supply them (*threshold inflation*). The number of poisoned events needed is about **alpha times the memory of the rule**: 11 for ACI, 25 for a 500-score rolling window, 90 to 468 for monthly recalibration at alpha = 0.05 (the *cost law*).
- With 25 poisoned logins drawn from real account histories, next-day detection of a geo-targeted attacker fell from 0.89 to 0.16 under ACI. Ordinary logins from many accounts (the *mirror attack*) raised friction from 5.3% to 18%.
- **Bounded adaptive step-up (BAS)** is an anti-windup version of ACI with a per-account cap and an audit identity. Under the same attack it kept detection at 0.74 at friction 4.29-4.57%. It does not help against an adversary with many accounts.
- All attackers are **simulated**; no real attack traffic was available. The guarantee is a control loop that needs anti-windup and audit, not a certificate.

## Repository layout

| Path | Content |
|---|---|
| `src/` | The whole pipeline: `extract_rba.py` (user sample), `feats.py` (features, simulated attackers S1-S4, poisoned logins), `train.py` (five scorers), `evalc.py`, `experiments.py`, `poison.py`, `ctrl.py` (rules and BAS), `robustness.py`, `theory_checks.py`, `realism.py`, `burnin.py`, `card.py` (second data set), `make_figures.py`, `compare.py` |
| `results/` | One JSON file per experiment group; every table and number in the paper is read from these |
| `figures/` | Figures 1-4 of the paper |
| `data/` | `download.sh` for the public data sets and `README.md` with sources and checksums |
| `run.sh` | Runs the whole pipeline step by step and compares the outcome with `results/` |
| `requirements.txt` | Pinned package versions |

## Data

Two public data sets are used. Neither is stored here (the login data is 1.1 GB compressed); `data/download.sh` fetches both and checks their checksums, and `data/README.md` lists sources, licences and checksums.

1. **Login Data Set for Risk-Based Authentication**, Wiefling, Jorgensen, Thunem and Lo Iacono (2022), CC BY 4.0, version 1.0.0: https://zenodo.org/records/6782156 (doi:10.5281/zenodo.6782156). 31.3 million real single-sign-on logins with synthesised feature values (IP, user agent and round-trip time are artificial).
2. **ULB credit-card fraud data** (284,807 transactions, Database Contents License): https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud, used as a second data set.

**Data derived from the login data.** Two intermediate files are built from the 1.1 GB data set and are not committed; `run.sh` rebuilds them (steps 3 and 4):

| File | What it is | How to rebuild it |
|---|---|---|
| `work/sub.parquet` | 345,299 login events of 86,396 users: every user whose id is a multiple of 50 (a 1-in-50 sample), plus every user with a confirmed account takeover; columns `ts, uid, rtt, ip, country, asn, ua, browser, os, device, succ, attip, ato` | `python src/extract_rba.py data/rba/rba-dataset.zip work/sub.parquet` (run from the repository root; the zip is streamed, not unpacked) |
| `work/feats.npz` | 490,677 rows: feature matrix `X`, the user's last 15 logins `S`, and metadata `M`, including the simulated attackers S1-S4 and the poisoned logins | `cd work && python ../src/feats.py` |

Expected checksums of a correct rebuild: `sub.parquet` md5 `33ddd583b8ea67dc436966723bf973f7`, `feats.npz` md5 `3a3db1fbc9a11b75f0d0cd693091d02f`.

**How the simulated data is created** (`src/feats.py`; fixed random seeds 0 and 1):

- *S1*: a login from an attacker IP with a random user agent. *S2*: a new IP in the victim's usual country. *S3*: as S2 with the victim's usual browser, operating system and device. *S4*: a replay of one of the victim's earlier logins, which no login feature can separate from the user. Each is attached to a sample of real legitimate logins and inherits that login's round-trip time.
- *Poison*: P1 is a login from a new IP, country, ASN, browser and device for an account of the attacked stratum; P2 a new IP in the account's usual country with a new device; P0 an ordinary login of the account (used for the mirror attack). They are built by the same feature code as every other login, from accounts that have real histories in the data.

## Reproduce

Needs Python 3, a laptop CPU (no GPU), about 4 GB of RAM and about 12 GB of free disk (the 1.1 GB login download, the credit-card file and the working files).

    git clone https://github.com/IncognitoGK9/risk-based-authentication-friction-control
    cd risk-based-authentication-friction-control
    bash run.sh

`run.sh` creates a virtual environment, installs the pinned packages, and runs 15 steps, printing `[step k/15]` with its usual duration. In order: packages; data (downloads and verifies both public data sets); user sample; features and attackers; training the five scorers with three seeds; AUC and calibration tables; poisoning experiments; identity, delay, contamination and cost-law checks; rule comparison; robustness over seeds, attack times and BAS settings; the card-transaction data; real versus simulated attackers; a cold-start check; the four figures; and a comparison with `results/`. The whole run takes roughly one to two hours.

Options: `bash run.sh --from 8` starts at step 8, `bash run.sh --fresh` redoes everything. A finished step is skipped on the next run, and a step is redone if its script changed. The log is `work/run.log`.

**What "reproduced" means here.** The last step runs `src/compare.py`, which compares your `work/*.json` with the committed `results/*.json` using tolerances taken from the spread over the three training seeds. The exact identities (the friction identity and the audit identity) must match to 1e-3. Friction of the learned scorers may differ by a few hundredths of a point, because neural-network and tree training are not bit-identical across machines. It exits with an error if any number is outside tolerance.

Software used: Python 3.9+, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, pyarrow 26.0.1, scikit-learn 1.9.1, lightgbm 4.7.0, torch 2.15.0, numba 0.68.1, matplotlib 3.11.2 (CPU only).

## Limitations

- The attackers and the poisoned logins are simulated; real attack traffic was not available.
- The login data set's feature values are synthetic and must not be used in production systems.
- Only 29 confirmed account takeovers fall in the test period, so detection rates against them have wide intervals.
- The results use a 1.1% user sample of the login data and one second data set (card transactions) with a different notion of history.

## Citing

See `CITATION.cff`.

**Earlier related work** by the same author:

> June 2016 (v1), Thesis, open access. Ombiro, Zablon; Chepken, Christopher. *Mobile-Based Multi-Factor Authentication Scheme for Mobile Banking.* https://zenodo.org/records/24049194

## Licence

Code: MIT (see `LICENSE`). Figures: CC BY 4.0. Data sets keep their own licences (see `data/README.md`).
