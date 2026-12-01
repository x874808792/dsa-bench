"""Verified, reversible source anchors for the optional KVAF metadata probes."""
from pathlib import Path

BASE = "vllm_ascend/distributed/kv_transfer/kvaf/pd/"
EDITS = {
    "sender.py": [
        ("    def initialize(self):\n", '    def initialize(self):\n        _meta.setup("P", self.dp_rank)\n'),
    ],
    "control.py": [
        ("    connection.sendall(", '    _meta.size("request_bytes", len(data))\n    connection.sendall('),
        ("    return _MetadataUnpickler", '    _meta.size("response_bytes", size)\n    return _MetadataUnpickler'),
        ("    host, _, port = endpoint.rpartition", '''    return _meta.observe_rpc("P_METADATA_RPC", "P", message,
                             lambda: _call_wire(endpoint, message, timeout))


def _call_wire(endpoint, message, timeout):
    host, _, port = endpoint.rpartition'''),
        ("                    result = (True, dispatch(_receive(self.request)))",
         '''                    message = _receive(self.request)
                    result = (True, _meta.observe_rpc("D_METADATA_HANDLER", "D", message,
                                                      lambda: dispatch(message)))'''),
    ],
    "receiver.py": [
        ("            source = self.sources[producer, layer].layout", "            plan_begin = _meta.start()\n            source = self.sources[producer, layer].layout"),
        ("            owner = (layer, member)", '''            if not skipped:
                _meta.finish("D_PULL_PLAN", plan_begin, request["id"], generation=message["generation"], layer=layer)
            owner = (layer, member)'''),
        ("                    transfer = self.raw_transfer(", "                    prepare_begin = _meta.start()\n                    transfer = self.raw_transfer("),
        ("                    job.transfers.append(transfer)", '''                    if prepare_begin is not None:
                        transfer._bench_prepare = (prepare_begin, job.request_id, job.generation, job.layer, batch)
                    job.transfers.append(transfer)'''),
        ("    def _cpu_pull(self, job, batch, ready, *, submit_only=False):", "    def _cpu_pull(self, job, batch, ready, *, submit_only=False):\n        prepare_begin = _meta.start()"),
        ("        job.transfers[-1] = transfer", '''        _meta.finish("D_CPU_PULL_PREPARE", prepare_begin, job.request_id,
                     generation=job.generation, layer=job.layer, path="cpu", batch=batch)
        job.transfers[-1] = transfer'''),
    ],
    "transfer.py": [
        ("        self.arrays = self._make_arrays()", '''        self.arrays = self._make_arrays()
        if getattr(self, "_bench_prepare", None) is not None:
            begin, req, generation, layer, batch = self._bench_prepare
            _meta.finish("D_NPU_PULL_PREPARE", begin, req, generation=generation,
                         layer=layer, batch=batch, path="npu")'''),
    ],
}


def instrument(path, source):
    import ast
    name = Path(path).name
    for old, new in EDITS[name]:
        if source.count(old) != 1:
            raise ValueError(f"{name}: incompatible metadata probe anchor {old!r}")
        source = source.replace(old, new, 1)
    lines = source.splitlines(keepends=True)
    offset = next(n.lineno for n in ast.parse(source).body
                  if isinstance(n, (ast.Import, ast.ImportFrom))
                  and getattr(n, "module", None) != "__future__")
    lines.insert(offset - 1, "from pd_barrier import metadata_trace as _meta\n")
    result = "".join(lines)
    compile(result, str(path), "exec")
    return result
