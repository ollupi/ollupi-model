// Splash 1.9.1 host-only check. Reuse upstream's synthetic RowReader and
// Fixture::stage, which checks each output slot against the original bytes.
#define main splash_upstream_test_main
#include "sparse_row_store_test.cpp"
#undef main

enum class Mode { DemandOnly, Ready, InFlight };

void runCase(Mode mode, const char *label) {
  rowBytes = 80;
  Fixture f(64, 32, 1, 16);
  const std::vector<uint32_t> ids{7, 7, 9};
  Gate gate;
  std::atomic<bool> first{true};
  if (mode == Mode::InFlight) {
    // One reader. Its first task cannot publish the batch until stage returns.
    f.reader->hook = [&](uint64_t) {
      if (first.exchange(false)) gate.wait();
    };
  }
  if (mode != Mode::DemandOnly) f.store->prefetch({ids.data(), 1});
  if (mode == Mode::Ready) f.store->drainPrefetch();
  if (mode == Mode::InFlight) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!gate.waiting.load() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    if (!gate.waiting.load()) {
      gate.release();
      f.store->drainPrefetch();
      throw std::runtime_error("reader did not enter the gate");
    }
  }
  SparseRowStageResult result{};
  try {
    result = f.stage(ids, false, SparseRowUse::Decode);
  } catch (...) {
    gate.release();
    f.store->drainPrefetch();
    throw;
  }
  gate.release();
  f.store->drainPrefetch();
  const auto stats = f.store->stats();
  const auto reads = f.reader->reads.load();
  require(stats.cachedRows == 2 && stats.evictions == 0, "unexpected cache contents");
  require(reads == (mode == Mode::InFlight ? 3u : 2u), "unexpected read count");
  require(reads == stats.prefetchReadRows + result.readRows, "inconsistent counters");
  require(f.stage(ids).hitRows == 2, "warm stage should hit both rows");
  std::cout << label << ',' << stats.prefetchReadRows << ',' << result.readRows << ','
            << reads << ',' << stats.cachedRows << ",pass\n";
}

int main() {
  std::cout << "mode,prefetch_rows,demand_rows,total_reads,cached_rows,byte_check\n";
  runCase(Mode::DemandOnly, "no_prefetch");
  runCase(Mode::Ready, "prefetch_ready");
  runCase(Mode::InFlight, "prefetch_in_flight");
}
