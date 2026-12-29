"""Read numeric, little-endian decision trees without deserializing Python objects."""

import hashlib
import json
import math
import struct
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE = struct.Struct("<iId")
PROBS = struct.Struct("<4d")


@lru_cache(maxsize=16)
def checked(file):
    sums = dict(
        line.split("  ", 1)[::-1]
        for line in (ROOT / "SHA256SUMS").read_text().splitlines()
    )
    key = "weights/" + file
    body = (ROOT / key).read_bytes()
    if hashlib.sha256(body).hexdigest() != sums.get(key):
        raise ValueError("Model checksum mismatch")
    return body


@lru_cache(maxsize=16)
def config(name):
    return json.loads(checked(name + ".json"))


def proba(name, meta, values):
    if len(values) != meta["width"] or not all(math.isfinite(x) for x in values):
        raise ValueError("Invalid forest input")
    x = struct.unpack("<%df" % len(values), struct.pack("<%df" % len(values), *values))
    data = checked(name + ".forest")
    total = [0.0] * meta["classes"]
    for start in meta["roots"]:
        i = start
        while True:
            if i >= meta["nodes"]:
                raise ValueError("Invalid node")
            field, right, value = NODE.unpack_from(data, i * NODE.size)
            if field == -1:
                if len(total) == 2:
                    total[0] += 1.0 - value
                    total[1] += value
                else:
                    leaf = PROBS.unpack_from(
                        data, meta["nodes"] * NODE.size + right * PROBS.size
                    )
                    for k, v in enumerate(leaf):
                        total[k] += v
                break
            if right <= i or not 0 <= field < len(x):
                raise ValueError("Invalid branch")
            i = i + 1 if x[field] <= value else right
    return [v / len(meta["roots"]) for v in total]
