# Post-Quantum Secure Federated Learning for Brain Tumor MRI Classification with Blockchain-Based Auditing

## Source archive (historical implementation)
This archive separates the three supplied Colab notebooks into topic-based Python files, retaining the order of cells and their source, including development attempts and recovery steps. It is not a clean standalone training pipeline. Colab shell/magic commands are commented for Python syntax compatibility; consult them when setting up the original runtime. See SOURCE_INDEX.md for exact provenance. Notebook outputs are excluded.

## Execution
Use Colab with Google Drive mounted and the original project directory `/content/drive/MyDrive/Multimodal_Healthcare_FL`. Review each cell marker (`# %%`) and run the appropriate cells in a shared kernel, not each file in a separate process. Historical stages can overwrite artifacts, generate keys or resume checkpoints; work on a copy of the project. Do not run every stage blindly. The requirements file is a starting dependency list, not a verified lockfile. liboqs native installation is also needed; see the extracted setup cells. Dataset downloads require your own Kaggle access. Existing manifests, MRI data, model checkpoints, audit files and encrypted vaults are not included. Do not publish vaults, credentials or patient identifiers.

## Organization
- 01_mri_baseline: dataset acquisition, duplicate detection, patient grouping, ResNet18 and initial FL.
- 02_secure_fl: baseline continuation, cryptographic modules, Flower integration, timestamp/replay handling, final evaluation and original blockchain audit.
- 03_signed_blockchain: subsequent signed-validator experiments, verification and demonstration. These are separate from the original five-block audit described in the manuscript; do not conflate results.
- mnist: previously extracted centralized MNIST benchmark.
- verification: supplied Scyther model and handoff notes.
- results: saved MNIST aggregate results.

## Validation limits
Extracted MRI and blockchain scripts were parsed with Python AST, not executed. Runtime dependencies, notebook state, GPU training and cryptographic tests have not been independently reproduced. This archive is suitable for source inspection; standalone reproducibility requires further integration and testing.
