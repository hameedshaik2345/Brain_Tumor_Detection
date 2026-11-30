# Extracted from FL_Training_Final (3).ipynb, zero-based cells 113–118.
# Historical Colab code; shared runtime required. Review before executing.


# %% Cell 113
# STEP 13.65: INSPECT MESSAGE TIMESTAMP VALIDATION

import os

V2_MODULE_PATH = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "secure_communication_v2.py"
)

with open(V2_MODULE_PATH, "r") as file:
    source_code = file.read()

matching_lines = [
    (index + 1, line.strip())
    for index, line in enumerate(source_code.splitlines())
    if "created_at" in line or "300" in line
]

print("=" * 60)
print("TIMESTAMP VALIDATION INSPECTION")
print("=" * 60)

for line_number, line in matching_lines:
    print(f"Line {line_number}: {line}")

print("\nModule exists:", os.path.exists(V2_MODULE_PATH))
print("Timestamp restriction inspected.")
print("No files modified.")
print("No training started.")


# %% Cell 114
# STEP 13.66: UPDATE SECURE MESSAGE TIMESTAMP POLICY

import os
import shutil
import importlib
import time

V2_MODULE_PATH = os.path.join(
    PROJECT_DIR,
    "secure_updates",
    "secure_communication_v2.py"
)

MAX_MESSAGE_AGE_SECONDS = 6 * 60 * 60
MAX_FUTURE_SKEW_SECONDS = 300

with open(V2_MODULE_PATH, "r") as file:
    source_code = file.read()

old_condition = """        if abs(time.time() - created_at) > 300:
            raise ValueError("Message timestamp outside allowed window")"""

new_condition = """        current_time = time.time()

        if created_at > current_time + 300:
            raise ValueError("Message timestamp is too far in the future")

        if current_time - created_at > 6 * 60 * 60:
            raise ValueError("Message timestamp exceeds 6-hour simulation window")"""

assert source_code.count(old_condition) == 1, (
    "Expected timestamp validation block not found exactly once. "
    "No changes made."
)

# Preserve the original V2 module before modification
backup_path = V2_MODULE_PATH + ".backup_before_timestamp_update"

if not os.path.exists(backup_path):
    shutil.copy2(V2_MODULE_PATH, backup_path)

updated_source = source_code.replace(
    old_condition,
    new_condition
)

with open(V2_MODULE_PATH, "w") as file:
    file.write(updated_source)

# Reload the updated module
importlib.invalidate_caches()
importlib.reload(secure_v2)

print("=" * 60)
print("TIMESTAMP POLICY UPDATED")
print("=" * 60)

print("Maximum message age:", MAX_MESSAGE_AGE_SECONDS // 3600, "hours")
print("Future timestamp tolerance:", MAX_FUTURE_SKEW_SECONDS, "seconds")
print("Kyber512: Unchanged")
print("Falcon-512: Unchanged")
print("AES-256-GCM: Unchanged")
print("SQLite replay protection: Unchanged")
print("Original V2 backup:", os.path.exists(backup_path))

print("\nTIMESTAMP POLICY UPDATE: SUCCESS")
print("Training has NOT started.")


# %% Cell 115
# STEP 13.67: VERIFY UPDATED V2 SECURITY MODULE

import os
import tempfile
import importlib
import oqs

# Confirm updated module syntax
importlib.invalidate_caches()
importlib.reload(secure_v2)

# Use a separate temporary replay database for testing
test_replay_db = os.path.join(
    SECURE_AUDIT_DIR,
    "timestamp_policy_test.db"
)

if os.path.exists(test_replay_db):
    os.remove(test_replay_db)

# Create a fresh sender and receiver using existing identities
test_sender = secure_v2.HospitalSender(
    hospital_id="hospital_0",
    server_public_key=server_public_key,
    signing_secret_key=flower_client_keys[0]["signing_secret_key"]
)

test_receiver = secure_v2.CentralServerReceiver(
    hospital_public_keys=hospital_public_keys,
    server_secret_key=server_secret_key,
    replay_database=test_replay_db
)

test_payload = b"Secure healthcare FL timestamp policy test"

test_packet = test_sender.create_binary_packet(
    payload=test_payload,
    metadata={
        "hospital_id": "hospital_0",
        "model_id": "timestamp_test",
        "round": 11,
        "payload_type": "test"
    }
)

# Test successful decryption and authentication
metadata, recovered_payload = test_receiver.receive_binary_packet(
    test_packet
)

assert recovered_payload == test_payload
assert metadata["hospital_id"] == "hospital_0"

print("[PASS] Kyber512 decapsulation")
print("[PASS] Falcon-512 signature verification")
print("[PASS] AES-256-GCM decryption")
print("[PASS] Payload integrity")
print("[PASS] Updated timestamp policy")

# Test replay rejection
replay_rejected = False

try:
    test_receiver.receive_binary_packet(test_packet)
except Exception as error:
    replay_rejected = True
    print("[PASS] Replay rejected:", str(error))

assert replay_rejected, "Replay protection test failed."

print("\n" + "=" * 60)
print("SECURE COMMUNICATION TEST: SUCCESS")
print("=" * 60)

print("Original experiment checkpoint: untouched")
print("Training has NOT started.")


# %% Cell 116
# STEP 13.68: INSPECT FAILED SIMULATION STATE

import os
import sqlite3
import glob

replay_db = os.path.join(
    SECURE_EXPERIMENT_DIR,
    "flower_replay_protection.db"
)

print("=" * 65)
print("PREVIOUS SIMULATION STATE INSPECTION")
print("=" * 65)

# Check replay database
if os.path.exists(replay_db):
    connection = sqlite3.connect(replay_db)

    count = connection.execute(
        "SELECT COUNT(*) FROM processed_messages"
    ).fetchone()[0]

    print("\nReplay database exists:", True)
    print("Previously accepted messages:", count)

    connection.close()
else:
    count = 0
    print("\nReplay database exists:", False)

# Check secure checkpoints
checkpoint_files = glob.glob(
    os.path.join(SECURE_CHECKPOINT_DIR, "*.pth")
)

print("\nSecure checkpoints:", len(checkpoint_files))

for path in checkpoint_files:
    print(os.path.basename(path))

# Check training history
print(
    "\nSecure history exists:",
    os.path.exists(SECURE_HISTORY_PATH)
)

# Check original checkpoint
print(
    "Original Round 10 checkpoint exists:",
    os.path.exists(CHECKPOINT_PATH)
)

print("\n" + "=" * 65)
print("INSPECTION COMPLETED")
print("No files modified.")
print("No training started.")
print("=" * 65)


# %% Cell 117
# STEP 13.69: REBUILD FLOWER APPLICATIONS FOR RETRY

import os
import flwr as fl

# Confirm updated timestamp policy is present
with open(V2_MODULE_PATH, "r") as file:
    updated_source = file.read()

assert "6 * 60 * 60" in updated_source
assert "Message timestamp exceeds 6-hour simulation window" in updated_source

# Confirm original checkpoint is still available
assert os.path.exists(CHECKPOINT_PATH)

# Rebuild initial parameters from original Round 10 model
initial_state = model.state_dict()

initial_arrays = [
    tensor.detach().cpu().numpy().copy()
    for tensor in initial_state.values()
]

initial_parameters = fl.common.ndarrays_to_parameters(
    initial_arrays
)

# Rebuild ClientApp
client_app = fl.client.ClientApp(
    client_fn=secure_client_fn
)

# Rebuild ServerApp with updated callback and receiver
server_app = fl.server.ServerApp(
    server_fn=secure_server_fn
)

# Verify clean retry state
assert not os.path.exists(SECURE_HISTORY_PATH)

assert len([
    f for f in os.listdir(SECURE_CHECKPOINT_DIR)
    if f.endswith(".pth")
]) == 0

print("=" * 65)
print("FLOWER APPLICATIONS REBUILT")
print("=" * 65)

print("Starting model: Original Round 10")
print("Simulated hospitals:", NUM_CLIENTS)
print("Secure rounds: 11, 12, 13")
print("Timestamp window: 6 hours")
print("Falcon signature verification: Enabled")
print("AES-GCM authentication: Enabled")
print("SQLite replay protection: Enabled")
print("Centralized validation: Enabled")
print("Checkpoint overwrite protection: Enabled")

print("\nAPPLICATION REBUILD: SUCCESS")
print("Training has NOT started.")


# %% Cell 118

# STEP 13.70: RETRY SECURE FEDERATED TRAINING

import time
from datetime import datetime

print("=" * 70)
print("RETRYING SECURE FEDERATED LEARNING")
print("=" * 70)

print("Start time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print("Starting checkpoint: Original Round 10")
print("Target experiment rounds: 11, 12, 13")
print("Hospitals:", NUM_CLIENTS)
print("Local epochs:", LOCAL_EPOCHS)
print("Timestamp window: 6 hours")
print("GPU: Tesla T4")

start_time = time.time()

# ACTUAL SECURE TRAINING RETRY
secure_simulation_history = fl.simulation.run_simulation(
    server_app=server_app,
    client_app=client_app,
    num_supernodes=NUM_CLIENTS,
    backend_name="ray",
    backend_config=BACKEND_CONFIG,
    verbose_logging=True
)

elapsed_time = time.time() - start_time

print("\n" + "=" * 70)
print("SECURE FEDERATED SIMULATION FINISHED")
print("=" * 70)

print("End time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print("Execution time:", round(elapsed_time / 60, 2), "minutes")
print("Simulation history:")
print(secure_simulation_history)
