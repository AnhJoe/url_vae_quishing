#!/bin/bash
# Second-Spark worker: frees boysen's GPU from Basalt, helps every stage through the shared ledger,
# then gives the GPU back to Basalt whatever happened.
cd /home/jlyon/work/url_vae_quishing || exit 1
systemctl --user stop basalt-qwen4
.venv/bin/python scripts/pipeline.py worker
rc=$?
systemctl --user start basalt-qwen4
exit $rc
