#!/bin/bash
# Second-Spark worker: waits for the stack search, frees boysen's GPU from Basalt, helps with the remaining stages,
# then gives the GPU back to Basalt whatever happened.
cd /home/jlyon/work/url_vae_quishing || exit 1
.venv/bin/python -c "
import time; from src.experiments import Ledger, dirs
L = Ledger(dirs(False)[0] / 'ledger.json')
while not L.get('stack'): time.sleep(300)
" || exit 1
systemctl --user stop basalt-qwen4
.venv/bin/python scripts/pipeline.py worker
rc=$?
systemctl --user start basalt-qwen4
exit $rc
