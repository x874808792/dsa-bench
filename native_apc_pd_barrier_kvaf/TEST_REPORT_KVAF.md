# KVAF adapter CPU validation

Environment: Python 3.12, CPU only. No Ascend hardware or real KVAF runtime was available.

Command: `python3 -m unittest discover -s tests -q`

136 tests passed, including all retained Phase2 tests and new KVAF tests:

- DDR and receiver slot capacity rejection; stale service snapshot rejection.
- Worker capacity snapshots with tracing disabled; active requests block reuse.
- D-first fixed-rank rendezvous, generation propagation, idempotent duplicate callback, route rejection.
- SDK profile flag selection and preservation of native state/sequence completion contract, using fake SDK objects.
- Transfer byte deduplication, overlapping stage separation, cumulative dropped-event accounting.
- Calls outside transfer context excluded from transfer statistics; no-connector platform configuration preserved.
- Pinned installer install/reinstall/restore/reject-changed-source tests.

An additional installation check used the actual downloaded reviewed Ascend sources: installed exactly two files, repeated installation modified zero files, compiled all guarded Python files, and restored all original SHA256 values.

Not validated here: real SDK profile payloads, A5 scheduling and DDR transfer, native multi-process DP routing, hardware failures/recovery, peak capacity, and profiling overhead. Run README_KVAF hardware acceptance before treating numbers as measured performance.
