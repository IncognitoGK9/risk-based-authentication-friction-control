# Data

The two data sets are not stored in git (size). `bash data/download.sh` fetches both and verifies the checksums. The files derived from the login data (`sub.parquet`, `feats.npz`) are rebuilt by `run.sh`; the main README gives the commands and their checksums.

| Data set | Size | Download | md5 | Licence | Nature |
|---|---|---|---|---|---|
| Login Data Set for RBA (Wiefling et al.) | 1.09 GB zip, 9 GB csv, 31.3 M logins | run `bash data/download.sh` (the source is set inside that script) | cc1b1078b3929650e6c08678caffcc57 | CC BY 4.0 | Synthesised from real SSO logins; IP, user-agent and RTT values are artificial. Benchmark only. |
| ULB credit-card fraud | 151 MB csv, 284,807 transactions, 492 fraud | https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv (original: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud, https://www.openml.org/d/1597) | e90efcb83d69faf99fcab8b0255024de | Database Contents License (DbCL) 1.0 | Real European card transactions over 48 h; features are PCA-anonymised. |

Derived files created by the scripts (kept in `work/`, not in git): `sub.parquet` (1-in-50 user sample plus all ATO users, 13 MB), `feats.npz` (features and simulated attackers, 25 MB), `parts/*.npy` and `scores.npz` (model scores).
