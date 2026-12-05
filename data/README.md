# Data

The two data sets are not stored in git in full (size). `bash data/download.sh` fetches both and verifies the checksums. `data/derived/` holds the sample and the features derived from the login data (see the main README); with it the 1.1 GB login download is skipped.

| Data set | Size | Download | md5 | Licence | Nature |
|---|---|---|---|---|---|
| Login Data Set for RBA (Wiefling et al.) | 1.09 GB zip, 9 GB csv, 31.3 M logins | run `bash data/download.sh` (the source is set inside that script) | cc1b1078b3929650e6c08678caffcc57 | CC BY 4.0 | Synthesised from real SSO logins; IP, user-agent and RTT values are artificial. Benchmark only. |
| ULB credit-card fraud | 151 MB csv, 284,807 transactions, 492 fraud | https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv (original: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud, https://www.openml.org/d/1597) | e90efcb83d69faf99fcab8b0255024de | Database Contents License (DbCL) 1.0 | Real European card transactions over 48 h; features are PCA-anonymised. |

Derived files created by the scripts: `sub.parquet` and `feats.npz` (included in `data/derived/`), and `parts/*.npy` and `scores.npz` (model scores, rebuilt by `run.sh` in `work/`).
