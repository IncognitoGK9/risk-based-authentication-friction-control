#!/usr/bin/env bash
# Downloads both data sets (skips files already present) and verifies md5 (works on macOS and Linux).
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p rba second
chk(){ python3 - "$1" "$2" <<'P'
import hashlib,sys
h=hashlib.md5()
with open(sys.argv[1],'rb') as f:
    for b in iter(lambda:f.read(1<<24),b''): h.update(b)
print(sys.argv[1], 'OK' if h.hexdigest()==sys.argv[2] else 'MD5 MISMATCH '+h.hexdigest()); sys.exit(0 if h.hexdigest()==sys.argv[2] else 1)
P
}
if [ -z "${SKIP_LOGIN:-}" ]; then
[ -f rba/rba-dataset.zip ] || curl -L -o rba/rba-dataset.zip "https://zenodo.org/api/records/6782156/files/rba-dataset.zip/content"
chk rba/rba-dataset.zip cc1b1078b3929650e6c08678caffcc57
fi
[ -f second/creditcard.csv ] || curl -L -o second/creditcard.csv "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
chk second/creditcard.csv e90efcb83d69faf99fcab8b0255024de
