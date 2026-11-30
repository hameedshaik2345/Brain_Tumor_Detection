# Extracted from Healthcare_Project_Continuation_ipynb.ipynb, zero-based cells 0–4.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 0

from google.colab import drive
drive.mount("/content/drive")

import os

# Find the uploaded project automatically,
# including when it is inside another folder.

PROJECT_DIR = None

for folder in os.listdir("/content/drive/MyDrive"):
    candidate = os.path.join(
        "/content/drive/MyDrive",
        folder,
        "Multimodal_Healthcare_FL"
    )

    if os.path.isdir(candidate):
        PROJECT_DIR = candidate
        break

# Also support a project directly in My Drive.
if PROJECT_DIR is None:
    candidate = "/content/drive/MyDrive/Multimodal_Healthcare_FL"

    if os.path.isdir(candidate):
        PROJECT_DIR = candidate

print("=" * 55)

if PROJECT_DIR:
    print("PROJECT FOUND SUCCESSFULLY")
    print("Project path:", PROJECT_DIR)

    print("\nProject folders:")
    for name in sorted(os.listdir(PROJECT_DIR)):
        print(" -", name)

    print("\nSecure updates available:",
          os.path.isdir(os.path.join(
              PROJECT_DIR, "secure_updates"
          )))
else:
    print("PROJECT NOT FOUND")
    print("Check your Google Drive folder structure.")

print("=" * 55)


# %% Cell 1

import os

print("=" * 60)
print("EXISTING PROJECT NOTEBOOKS")
print("=" * 60)

notebooks = []

for root, dirs, files in os.walk(PROJECT_DIR):
    for filename in files:
        if filename.endswith(".ipynb"):
            full_path = os.path.join(root, filename)
            notebooks.append(full_path)
            print(f"\nNotebook {len(notebooks)}:")
            print(full_path)

print("\n" + "=" * 60)
print("Total notebooks found:", len(notebooks))
print("=" * 60)


# %% Cell 2

import os

print("=" * 60)
print("CHECKING EXISTING SECURITY AND BLOCKCHAIN FILES")
print("=" * 60)

secure_dir = os.path.join(PROJECT_DIR, "secure_updates")

for root, dirs, files in os.walk(secure_dir):
    # Only show files relevant to continuing the project
    for filename in sorted(files):
        if (
            filename.endswith(".json")
            or filename.endswith(".py")
            or filename.endswith(".csv")
            or "blockchain" in filename.lower()
        ):
            relative = os.path.relpath(
                os.path.join(root, filename),
                PROJECT_DIR
            )
            print(relative)

print("\nCHECK COMPLETED")


# %% Cell 3

import os
import json

BLOCKCHAIN_PATH = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "blockchain_audit",
    "healthcare_fl_blockchain.json"
)

with open(BLOCKCHAIN_PATH, "r") as f:
    blockchain_data = json.load(f)

print("=" * 60)
print("EXISTING BLOCKCHAIN STRUCTURE")
print("=" * 60)

print("Data type:", type(blockchain_data).__name__)

if isinstance(blockchain_data, list):
    blocks = blockchain_data
elif isinstance(blockchain_data, dict):
    print("Top-level keys:", list(blockchain_data.keys()))
    blocks = blockchain_data.get("chain",
             blockchain_data.get("blocks", []))
else:
    blocks = []

print("\nTotal blocks:", len(blocks))

for block in blocks:
    print("\nBlock index:", block.get("index"))
    print("Fields:", list(block.keys()))
    print("Transactions:", len(block.get("transactions", [])))

    if "validator_approvals" in block:
        print("Validator approvals:", block["validator_approvals"])

print("\n" + "=" * 60)
print("BLOCKCHAIN INSPECTION COMPLETED")
print("No blockchain data modified")
print("=" * 60)


# %% Cell 4

# =====================================================
# FIX FALCON-512 IMPORT - COLAB
# =====================================================

import sys
import subprocess

print("Installing compatible pqcrypto version...")

subprocess.check_call([
    sys.executable,
    "-m", "pip",
    "install",
    "--force-reinstall",
    "--no-cache-dir",
    "pqcrypto==0.3.3"
])

# Remove previously loaded pqcrypto modules
for name in list(sys.modules):
    if name == "pqcrypto" or name.startswith("pqcrypto."):
        del sys.modules[name]

from pqcrypto.sign import falcon_512

# Test key generation
public_key, secret_key = falcon_512.generate_keypair()

# Test digital signature
message = b"Healthcare Blockchain Validator Test"
signature = falcon_512.sign(secret_key, message)

# Test verification
result = falcon_512.verify(
    public_key,
    message,
    signature
)

assert result is True

print("\nFALCON-512 SETUP SUCCESSFUL")
print("Public key:", len(public_key), "bytes")
print("Private key:", len(secret_key), "bytes")
print("Signature:", len(signature), "bytes")
print("Signature verified:", result)
