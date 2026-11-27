"""Apply the verified RC2 trace probes, including upgrades from the legacy installer."""

import hashlib
import json
from pathlib import Path

SPEC = json.loads(Path(__file__).with_name("patch_spec.json").read_text())
CONNECTOR = SPEC["path"]
IMPORT = "from dsa_bench.mooncake import runtime as _trace"
OLD_IMPORT = "from . import mooncake_bench_trace as _trace"


def instrument(path, current):
    def apply(source):
        data = source.encode()
        if (
            hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            != SPEC["upstream_blob"]
        ):
            raise ValueError(
                "Mooncake trace requires the verified RC2 connector "
                + SPEC["upstream_commit"]
            )
        for edit in SPEC["edits"]:
            if source.count(edit["old"]) != 1:
                raise ValueError("Mooncake trace anchor differs")
            source = source.replace(edit["old"], edit["new"], 1)
        return source

    if OLD_IMPORT in current:
        original = path.with_name(path.name + ".before_bench_trace").read_text()
        if apply(original) != current:
            raise ValueError("legacy Mooncake trace differs from verified patch")
        result = current.replace(OLD_IMPORT, IMPORT, 1)
    else:
        result = apply(current).replace(OLD_IMPORT, IMPORT, 1)
    compile(result, str(path), "exec")
    return result
