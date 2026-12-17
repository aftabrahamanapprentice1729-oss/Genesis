# Reproducibility

Run commands from the project root. The frozen environment uses Python 3.14.10 and NumPy 2.5.5. On the release machine use the existing `.venv`. For a fresh local environment with the matching Python interpreter, use `python3.14 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`. The historical requirements file describes the full environment, including plotting and notebooks. Fresh installation and cross-platform binary compatibility remain unverified.

## Regression suite with saved exports

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export GENESIS_GCB_RUN=experiments/COGNITION-0006/results/20261217-141356-197218
export GENESIS_MNEMOSYNE_RUN=experiments/COGNITION-0005/results/20261217-133712-041326
export GENESIS_NOESIS_RUN=experiments/COGNITION-0004/results/20261217-025841-378845
export GENESIS_SOPHIA_RUN=experiments/COGNITION-0003/results/20261217-015723-704890
export GENESIS_COGNITION_0002_RUN=experiments/COGNITION-0002/results/20261217-004836-151199
.venv/bin/python -m unittest discover -s tests -p 'test_cognition_*.py' -v
```

Five archived-output checks require the run variables. The LOGOS pilot lives under [logos-results](experiments/COGNITION-0001/logos-results/20261216-225124-373395). Its command is in [LOGOS_INSTALL.md](LOGOS_INSTALL.md).

## Reusing the freeze

Inspect [RELEASE_MANIFEST.json](RELEASE_MANIFEST.json) for checkpoint and benchmark hashes and the complete commands. [SYNTHESIS's reproduction section](experiments/COGNITION-0006/report.md#artifacts-and-reproduction) specifies reference verification, frozen evaluation, the two independent cohort manifests, development, closeout and secondary characterization. Use new output names. Running `experiment.py` evaluates the fixed GCB-1 tasks and allocates a timestamped output. For archived evidence, read `replication-v1/` and the three recorded cohort folders specified in the manifest. Existing checkpoint files are sufficient to reproduce those evaluations.

Checkpoint bundles contain Python serialization. Load only the locally trusted artifacts after checking the pinned SHA-256. The loader checks the exact source version, Python and NumPy versions, and payload integrity. A reference development command preserves the original checkpoint as evidence and is intended for deliberate reproduction in a separate copy using the documented protocol.

## Archived release assets

From the repository root, extract `genesis-release-0001-checkpoints.tar.gz` and `genesis-release-0001-evidence.tar.gz` after verifying their SHA-256 hashes. Archive paths match the frozen runners. The reference snapshot inventory of the private working tree is excluded.

The three GCB-1 cohort decisions have a repository-relative `reference` field in the evidence bundle. Other values are preserved. `RELEASE_MANIFEST.json` retains the checksums of the original freeze, and the asset file manifest records the original and distributed hashes for those decisions. The benchmark definition, scores and checkpoint bytes are preserved.
