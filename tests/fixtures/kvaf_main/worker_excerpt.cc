#include "remote_pull_service.h"
#include "offload_client.h"
#include <cstdio>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <algorithm>
#include <sys/socket.h>

namespace kvaf::remote_pull {
namespace {
using Clock = std::chrono::steady_clock;
std::uint64_t Nanos(Clock::duration duration) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
}
struct ReadTrace { Clock::time_point launch, begin, end; };
Result Convert(const Status& s) { return s.ok() ? Result::Ok : s.code() == StatusCode::kInDoubt ? Result::InDoubt : Result::Failed; }
struct Session {
  RegionInfo region{};
  MemoryDesc source{};
  ConnectionDesc peer{}, local{};
  std::unordered_map<std::uint64_t, MemoryDesc> memories;
  std::uint32_t memory_count{1};
  std::uint64_t mr_id{1};
  std::unique_ptr<offload::Backend> backend;
  std::uint64_t sequence{}, operation{};
  std::vector<Span> submitted;
  State state{State::Connecting};
  std::mutex mutex;
  std::condition_variable completed;
  std::condition_variable work_available;
  std::shared_ptr<ReadTrace> queued_trace;
  bool work_pending{}, worker_stopping{};
  std::thread worker;

  // Called with mutex held. Start lazily so first-batch startup remains part
  // of worker_start; later batches measure notification/lock/scheduling only.
  void StartWorker(std::uint64_t source_id) {
    if (worker.joinable()) return;
    worker = std::thread([this, source_id] {
      std::unique_lock<std::mutex> lock(mutex);
      for (;;) {
        work_available.wait(lock, [this] { return work_pending || worker_stopping; });
        if (!work_pending) return;
        auto read_trace = std::move(queued_trace);
        work_pending = false;
        lock.unlock();
        Status result;
        if (read_trace) read_trace->begin = Clock::now();
        try { result = backend->Read(submitted); }
        catch (...) { result = Status::InDoubt("exception in remote READ worker"); }
        if (read_trace) read_trace->end = Clock::now();
        lock.lock();
        state = result.ok() ? State::Done : result.code() == StatusCode::kInDoubt ? State::InDoubt : State::Failed;
        completed.notify_all();
        std::fprintf(stderr, "[KVAF_CPU] REMOTE_PULL_DONE region=%llu source=%llu sequence=%llu mr=%llu state=%u detail=%s\n",
            (unsigned long long)region.id, (unsigned long long)source_id, (unsigned long long)sequence,
            (unsigned long long)mr_id, unsigned(state), result.message().c_str());
      }
    });
  }

  void StopWorker() {
    {
