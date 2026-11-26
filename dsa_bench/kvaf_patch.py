"""Bundled K-side trace identity patch; no protocol changes."""

PATCH = '--- /dev/null\n+++ b/runtime/src/cpu_pull_trace_context.h\n@@ -0,0 +1,22 @@\n+#pragma once\n+\n+#include <cstdint>\n+\n+namespace kvaf::offload {\n+// Thread-local identity only; no protocol changes or cross-thread handoff.\n+// Zero values identify standalone SDK reads without a remote PD task.\n+struct CpuPullTraceIdentity {\n+  std::uint64_t region{}, epoch{}, source{}, sequence{}, mr{};\n+};\n+inline thread_local CpuPullTraceIdentity cpu_pull_trace_identity;\n+class CpuPullTraceScope {\n+ public:\n+  explicit CpuPullTraceScope(CpuPullTraceIdentity identity)\n+      : previous_(cpu_pull_trace_identity) { cpu_pull_trace_identity = identity; }\n+  ~CpuPullTraceScope() { cpu_pull_trace_identity = previous_; }\n+  CpuPullTraceScope(const CpuPullTraceScope&) = delete;\n+  CpuPullTraceScope& operator=(const CpuPullTraceScope&) = delete;\n+ private:\n+  CpuPullTraceIdentity previous_;\n+};\n+}  // namespace kvaf::offload\n--- a/runtime/src/cpu_pull_urma.cc\n+++ b/runtime/src/cpu_pull_urma.cc\n@@ -1,5 +1,6 @@\n #include "cpu_pull_urma.h"\n #include "cpu_pull_profile.h"\n+#include "cpu_pull_trace_context.h"\n #include "urma_device_abi.h"\n #include "urma_transport.h"\n \n@@ -300,11 +301,15 @@\n       if (profile_each_) std::fprintf(stderr, "[KVAF_CPU] CPU_PULL_PROFILE mode=batch status=%u spans=%zu bytes=%llu "\n           "build_us=%.1f post_us=%.1f cq_wait_us=%.1f total_us=%.1f read_wrs=%zu "\n           "post_calls=%zu tail_cqes=%zu waves=%zu active_jettys=%zu plan_reused=%u cpu_threads=1 "\n-          "checksum_included=0 profile_id=%llu batch=%llu mr=%llu\\n", unsigned(status.code()), spans.size(),\n+          "checksum_included=0 profile_id=%llu batch=%llu mr=%llu region_id=%llu region_epoch=%llu source_id=%llu sequence=%llu\\n", unsigned(status.code()), spans.size(),\n           static_cast<unsigned long long>(stats.bytes), stats.build_us, stats.post_us, stats.cq_us,\n           total_us, stats.wrs, stats.posts, stats.cqes, stats.waves,\n           stats.jettys, unsigned(stats.reused), (unsigned long long)profile_id_, (unsigned long long)profile_batch_,\n-          (unsigned long long)selected_mr_);\n+          (unsigned long long)selected_mr_,\n+          (unsigned long long)cpu_pull_trace_identity.region,\n+          (unsigned long long)cpu_pull_trace_identity.epoch,\n+          (unsigned long long)cpu_pull_trace_identity.source,\n+          (unsigned long long)cpu_pull_trace_identity.sequence);\n       if (!status.ok()) ReportProfile("read_error");\n     }\n     return status;\n@@ -670,3 +675,4 @@\n       ? std::make_unique<UrmaBackend>(context, memory, bytes, token, std::move(lease), std::move(destination)) : nullptr;\n }\n }\n+\n--- a/runtime/src/remote_pull_service.cc\n+++ b/runtime/src/remote_pull_service.cc\n@@ -1,5 +1,6 @@\n #include "remote_pull_service.h"\n #include "offload_client.h"\n+#include "cpu_pull_trace_context.h"\n #include <cstdio>\n #include <mutex>\n #include <thread>\n@@ -233,6 +234,7 @@\n   s.submitted = spans; s.state = State::Running;\n   try {\n     s.worker = std::thread([&s, id = r.source_id] {\n+      offload::CpuPullTraceScope trace({s.region.id, s.region.epoch, id, s.sequence, s.mr_id});\n       Status result;\n       try { result = s.backend->Read(s.submitted); }\n       catch (...) { result = Status::InDoubt("exception in remote READ worker"); }\n@@ -258,3 +260,4 @@\n   const auto response = Dispatch(r, spans); offload::WriteBytes(fd, &response, ResponseBytes(header.command));\n }\n }\n+\n'

# KVAF 95a14f1c reuses a worker. Snapshot each READ identity under the session lock.
PERSISTENT_WORKER_PATCH = (
    PATCH[: PATCH.index("--- a/runtime/src/remote_pull_service.cc")]
    + """--- a/runtime/src/remote_pull_service.cc
+++ b/runtime/src/remote_pull_service.cc
@@ -1,5 +1,6 @@
 #include "remote_pull_service.h"
 #include "offload_client.h"
+#include "cpu_pull_trace_context.h"
 #include <cstdio>
 #include <chrono>
 #include <condition_variable>
@@ -46,6 +47,7 @@
         if (!work_pending) return;
         auto read_trace = std::move(queued_trace);
         work_pending = false;
+        offload::CpuPullTraceScope trace({region.id, region.epoch, source_id, sequence, mr_id});
         lock.unlock();
         Status result;
         if (read_trace) read_trace->begin = Clock::now();
"""
)
