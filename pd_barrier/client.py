"""Background control I/O. Scheduler hot path only reads memory / queues events."""

from __future__ import annotations

import copy
import json
import os
import socket
import threading
import time
import urllib.request
import urllib.error
import uuid
from pathlib import Path
from collections import deque

from .protocol import BarrierError, TERMINAL, capacity_required


def rpc(url, token, path, data=None, timeout=2.0):
    raw = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=raw,
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
        },
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        req, timeout=timeout
    ) as response:
        return json.load(response)


class RankBridge:
    def __init__(self, config, capacity):
        self.rank = int(config["rank"])
        self.url, self.token = config["url"], config["token"]
        self.poll = float(config.get("poll_seconds", 0.01))
        self.lease = float(config.get("lease_seconds", 5.0))
        if not 0.005 <= self.poll <= 1 or not 2 <= self.lease <= 8:
            raise BarrierError("poll_seconds must be [0.005,1], lease_seconds [2,8]")
        self.instance = uuid.uuid4().hex
        self.domain = f"{socket.gethostname()}:{os.getpid()}:{self.instance}"
        try:
            self.host_domain = (
                Path("/proc/sys/kernel/random/boot_id").read_text().strip()
                + ":"
                + os.readlink("/proc/self/ns/time")
            )
        except OSError:
            self.host_domain = self.domain  # unknown cross-process clock: do not align
        self.capacity = copy.deepcopy(capacity)
        self.lock = threading.RLock()
        self.pending = deque()
        self.epoch = None
        self.last_ok = 0.0
        self.error = None
        self.idle = True
        self.reserved_epoch = None
        self.drained_epoch = None
        self.armed_epoch = None
        self.stop = threading.Event()
        self.thread = threading.Thread(
            target=self._run, name="pd-barrier-control", daemon=True
        )
        self.thread.start()

    def emit(self, event, **fields):
        with self.lock:
            if len(self.pending) >= 65536:
                self.error = "CONTROL_QUEUE_OVERFLOW"
                return
            self.pending.append(
                {
                    "event": event,
                    "timestamp_monotonic_ns": time.monotonic_ns(),
                    "clock_domain": self.domain,
                    "host_clock_domain": self.host_domain,
                    **fields,
                }
            )

    def read(self):
        with self.lock:
            error = self.error
            if self.epoch and time.monotonic() - self.last_ok > self.lease:
                error = "COORDINATOR_LEASE_EXPIRED"
            return copy.deepcopy(self.epoch), error

    def set_idle(self, idle, free_blocks):
        with self.lock:
            self.idle = idle
            if idle:
                self.capacity["free_blocks"] = free_blocks

    def fail(self, reason):
        with self.lock:
            if self.epoch:
                self.emit(
                    "ABORT", epoch_id=self.epoch["manifest"]["epoch_id"], reason=reason
                )
            self.error = reason

    def _run(self):
        registered = False
        while not self.stop.is_set():
            try:
                if not registered:
                    snapshot = rpc(
                        self.url,
                        self.token,
                        "/hello",
                        {
                            "rank": self.rank,
                            "instance": self.instance,
                            "capacity": self.capacity,
                        },
                    )
                    registered = True
                    print(f"PD_BARRIER_REGISTERED rank={self.rank}", flush=True)
                else:
                    with self.lock:
                        sent = list(self.pending)[:1024]
                    snapshot = rpc(
                        self.url,
                        self.token,
                        "/heartbeat",
                        {"rank": self.rank, "instance": self.instance, "events": sent},
                    )
                    with self.lock:
                        for _ in sent:
                            self.pending.popleft()
                with self.lock:
                    self.last_ok = time.monotonic()
                    self.epoch = snapshot["epoch"]
                    if self.epoch:
                        e = self.epoch
                        eid = e["manifest"]["epoch_id"]
                        if e["status"] == "RESERVING" and self.reserved_epoch != eid:
                            if not self.idle or self.error:
                                self.emit(
                                    "ABORT",
                                    epoch_id=eid,
                                    reason="RANK_NOT_IDLE_OR_UNHEALTHY",
                                )
                            else:
                                if "kvaf_rank" in self.capacity:
                                    from .kvaf_support import refresh

                                    refresh(self.capacity)
                                capacity_required(e["manifest"], self.capacity)
                                self.reserved_epoch = eid
                                self.emit("RESERVED", epoch_id=eid)
                        if e["status"] == "PREPARING" and self.armed_epoch != eid:
                            self.armed_epoch = eid
                            self.emit("ARMED", epoch_id=eid)
                        if (
                            e["status"] in TERMINAL
                            and self.idle
                            and self.drained_epoch != eid
                        ):
                            if "kvaf_rank" in self.capacity:
                                from .kvaf_support import snapshot

                                if not snapshot(self.capacity["kvaf_rank"])["idle"]:
                                    self.stop.wait(self.poll)
                                    continue
                            self.drained_epoch = eid
                            self.emit("DRAINED", epoch_id=eid)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")
                if exc.code == 409 and "unknown rank instance" in detail:
                    with self.lock:
                        if self.idle and (
                            self.epoch is None or self.epoch["status"] in TERMINAL
                        ):
                            registered = False
                            self.pending.clear()
                            self.epoch = None
                            self.reserved_epoch = self.armed_epoch = (
                                self.drained_epoch
                            ) = None
                        else:
                            self.fail(
                                "COORDINATOR_RESTART_DURING_EPOCH: restart D after cleanup"
                            )
                print(
                    f"PD_BARRIER_CONTROL_ERROR rank={self.rank} HTTP={exc.code}",
                    flush=True,
                )
            except BarrierError as exc:
                self.fail(str(exc))
            except Exception as exc:
                print(
                    f"PD_BARRIER_CONTROL_ERROR rank={self.rank} type={type(exc).__name__}",
                    flush=True,
                )
                # Retry transient transport errors. read() closes admission and
                # aborts active work after local lease expiry, never fails open.
                pass
            self.stop.wait(self.poll)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=3)
