SECURE FL SCYTHER HANDOFF
=========================

Purpose
-------
This package contains the current Scyther SPDL protocol model for the
hospital-client to central-server communication in the brain MRI federated
learning project.

Included
--------
- SecureFL_Scyther_Model_v3.spdl

Important scope and limitations
-------------------------------
- This is a symbolic protocol abstraction, not a proof of the implementation
  or mathematics of Kyber512, Falcon-512, HKDF-SHA256, or AES-256-GCM.
- The session key abstracts the output of KEM + HKDF.
- Public-key encryption abstracts KEM encapsulation.
- Symmetric encryption abstracts AES-GCM.
- Digital signatures abstract Falcon signatures.
- The current model does not model the persistent SQLite replay database,
  timestamp freshness checks, Flower transport details, or blockchain
  consensus. Do not claim these are formally verified by this model.
- The reported initial run on the original developer's Windows machine showed
  eight claims as OK. Each recipient should run the model locally and retain
  their own output; do not treat this note as a substitute for their run.

How to run on Windows
---------------------
1. Download/extract the official Scyther Windows release.
2. Open PowerShell in the folder containing the Scyther executable directory
   and this SPDL file.
3. Run (adjust the executable path if your folder differs):

   .\Scyther\scyther-w32.exe .\SecureFL_Scyther_Model_v3.spdl

4. Save the full terminal output and a screenshot.

Expected claim labels in this baseline model
---------------------------------------------
Hospital role H:
- Secret (sessionkey)
- Niagree
- Nisynch
- Alive

Server role S:
- Secret (sessionkey)
- Niagree
- Nisynch
- Alive

A successful result only applies to this abstract model and the bounds/configuration
used by Scyther. Review any warnings, attacks, or parser errors rather than
assuming success.

Next integration work
---------------------
Before connecting this model to the Python project, compare every modeled
message field and cryptographic operation with the actual packet-building and
packet-verification code. Then update the model to match the implemented
protocol, add explicit replay/freshness and identity assumptions where
appropriate, rerun Scyther, and document exactly what was and was not verified.

Scyther is not automatically connected to the Python/Federated Learning
application by this file. It is a separate formal-analysis step unless a
reproducible validation command or CI script is deliberately added.
