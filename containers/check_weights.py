"""Build-time check: every weight in the lock file is present and its SHA-256 matches.

usage: check_weights.py Cargo/weights.lock.json /opt/patternenhancer/weights
A weight with id `a/b` lives in `<root>/a/b/model.safetensors`; its config.json must match `config_sha256` too. Exit 1 on the first problem listing all of them.
"""
import hashlib
import json
import sys
from pathlib import Path

lock, root = Path(sys.argv[1]), Path(sys.argv[2])
bad = []


def digest(file):
    return hashlib.file_digest(file.open("rb"), "sha256").hexdigest()


for entry in json.loads(lock.read_text())["weights"]:
    card = entry["card"]
    file = root / card["id"] / "model.safetensors"
    config = file.with_name("config.json")
    if not entry.get("config_sha256"):
        bad.append(f"no config_sha256 in the lock for {card['id']}")
    elif not config.is_file() or digest(config) != entry["config_sha256"]:
        bad.append(f"config.json of {card['id']} is missing or changed")
    if not file.is_file():
        bad.append(f"missing {file}")
    elif not card.get("sha256"):
        bad.append(f"no sha256 in the lock for {card['id']}")
    elif (got := digest(file)) != card["sha256"]:
        bad.append(f"hash mismatch {card['id']}: lock {card['sha256']}, file {got}")
third_party = json.loads(lock.read_text()).get("third_party", [])
for item in third_party:
    file = root / item["path"]
    if not file.is_file() or digest(file) != item["sha256"]:
        bad.append(f"missing or changed {file}")
if bad:
    sys.exit("weights do not match Cargo/weights.lock.json:\n  " + "\n  ".join(bad))
print(f"{len(json.loads(lock.read_text())['weights'])} weights and {len(third_party)} files of other projects verified")
