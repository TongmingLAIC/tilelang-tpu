// Common timing boundary for both compilers. Generated binding supplies
// prepare_api(), entry_name(), group_count(), and core_count().
#include <tpuv7_rt.h>
#include <tpuDNN.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
tpuRtStream_t stream = nullptr;
tpuRtKernelModule_t tpu_module = nullptr;
#include "binding.inc"

static void check(int code, const char *what) {
  if (code) throw std::runtime_error(std::string(what) + ": " + std::to_string(code));
}

// Bound one launch / progress gap, rather than a healthy 100-sample batch.
// Updates stay outside timing boundaries; cmodel has its own longer budget.
#ifndef USING_CMODEL
static std::atomic<int64_t> progress_deadline_ns{0};
static void heartbeat() {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
  progress_deadline_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
      deadline.time_since_epoch()).count(), std::memory_order_relaxed);
}
static void start_watchdog() {
  heartbeat();
  std::thread([] {
    while (true) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
      auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
      if (now > progress_deadline_ns.load(std::memory_order_relaxed)) {
        fprintf(stderr, "TPU_BENCH_ERROR=native launch/progress stalled for 120 seconds\n");
        std::_Exit(124);
      }
    }
  }).detach();
}
#else
static void heartbeat() {}
static void start_watchdog() {}
#endif
// SG2260E time CSR frequency, independently checked against device POSIX
// nanoseconds by the board calibration probe.
#ifdef BENCH_DEVICE_CLOCK
static constexpr unsigned long long device_tick_hz = 50000000;
#endif
int main(int argc, char **argv) {
  try {
    if (argc < 5) throw std::runtime_error("runner module manifest warmup repeats");
    const int warmup = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
    if (warmup < 0 || repeats < 0) throw std::runtime_error("negative repetition count");
    std::ifstream manifest(argv[2]);
    if (!manifest) throw std::runtime_error("missing buffer manifest");
    std::vector<std::vector<char>> host;
    std::vector<void *> device;
    std::vector<std::string> filenames;
    std::vector<size_t> sizes;
    std::string filename; size_t bytes;
    while (manifest >> filename >> bytes) {
      filenames.push_back(filename);
      sizes.push_back(bytes);
      host.emplace_back(filename == "@workspace" ? 0 : bytes);
      if (filename == "@workspace") continue;
      std::ifstream file(filename, std::ios::binary);
      if (!file.read(host.back().data(), bytes)) throw std::runtime_error("short input " + filename);
    }
    if (host.empty()) throw std::runtime_error("empty manifest");
    start_watchdog();
    check(tpuRtInit(), "init");
    check(tpuRtSetDevice(0), "device");
    check(tpuRtStreamCreate(&stream), "stream");
    fprintf(stderr, "TPU_BENCH_PHASE=module_load\n");
    tpu_module = tpuRtKernelLoadModuleFile(argv[1], stream);
    if (!tpu_module) throw std::runtime_error("module load");
    for (size_t i = 0; i < host.size(); ++i) {
      void *ptr = nullptr;
      check(tpuRtMalloc(&ptr, sizes[i], 0), "malloc");
      if (filenames[i] != "@workspace")
        check(tpuRtMemcpyS2D(ptr, host[i].data(), sizes[i]), "H2D");
      device.push_back(ptr);
    }
#ifdef BENCH_DEVICE_CLOCK
    // One disjoint cache line for each participating device core.
    std::vector<uint64_t> stamps(8 * core_count());
    void *clock_buffer = nullptr;
    check(tpuRtMalloc(&clock_buffer, stamps.size() * sizeof(uint64_t), 0), "clock buffer");
    check(tpuRtMemcpyS2D(clock_buffer, stamps.data(), stamps.size() * sizeof(uint64_t)), "clear clock buffer");
    auto abi_buffers = device;
    abi_buffers.push_back(clock_buffer);
    auto api = prepare_api(abi_buffers);
#else
    auto api = prepare_api(device);
#endif
    auto launch = [&]() {
      check(tpuRtKernelLaunch(tpu_module, entry_name(), api.data(), api.size(),
                             group_count(), core_count(), stream), "launch");
      check(tpuRtStreamSynchronize(stream), "synchronize");
    };
    auto release = [&]() {
#ifdef BENCH_DEVICE_CLOCK
      check(tpuRtFree(&clock_buffer, 0), "clock buffer free");
#endif
      for (auto ptr : device) check(tpuRtFree(&ptr, 0), "free");
      check(tpuRtKernelUnloadModule(tpu_module, stream), "unload");
      check(tpuRtStreamDestroy(stream), "stream destroy");
    };
    // A numerical run always precedes warmup and measurements.
    fprintf(stderr, "TPU_BENCH_PHASE=numerical_launch\n");
    heartbeat();
    launch();
    fprintf(stderr, "TPU_BENCH_PHASE=numerical_output\n");
    for (size_t i = 0; i < device.size(); ++i) {
      if (filenames[i] == "@workspace") continue;
      check(tpuRtMemcpyD2S(host[i].data(), device[i], host[i].size()), "D2H");
      std::ofstream file(filenames[i] + ".out", std::ios::binary);
      file.write(host[i].data(), host[i].size());
      if (!file) throw std::runtime_error("output write");
    }
    if (argc > 5 && std::string(argv[5]) == "--validate") {
      // The parent supplies a duplex socket on stdin. All .out files are
      // closed before Python reads them. Only explicit approval permits reuse.
      fprintf(stderr, "TPU_BENCH_PHASE=validation\n");
      heartbeat();
      char reply = 0;
      if (write(STDIN_FILENO, "?", 1) != 1 || read(STDIN_FILENO, &reply, 1) != 1 || reply != 'Y') {
        release();
        throw std::runtime_error("first output was not approved");
      }
    }
    fprintf(stderr, "TPU_BENCH_PHASE=warmup\n");
    for (int i = 0; i < warmup; ++i) { heartbeat(); launch(); }
    fprintf(stderr, "TPU_BENCH_PHASE=measurement\n");
    std::vector<double> times;
#ifdef BENCH_DEVICE_CLOCK
    std::vector<std::vector<uint64_t>> receipts;
    std::vector<uint64_t> previous_ends(core_count(), 0);
    // An absent first measured write must not reuse a valid warmup receipt.
    check(tpuRtMemcpyS2D(clock_buffer, stamps.data(), stamps.size() * sizeof(uint64_t)), "clear warmup stamps");
#endif
    for (int i = 0; i < repeats; ++i) {
      heartbeat();
#ifdef BENCH_DEVICE_CLOCK
#ifdef USING_CMODEL
      throw std::runtime_error("device timestamps require PCIe");
#else
      launch();
      check(tpuRtMemcpyD2S(stamps.data(), clock_buffer, stamps.size() * sizeof(uint64_t)), "read device clock");
      uint64_t first = UINT64_MAX, last = 0;
      for (int core = 0; core < core_count(); ++core) {
        uint64_t start = stamps[8 * core], end = stamps[8 * core + 1];
        if (start <= previous_ends[core] || end <= start)
          throw std::runtime_error("missing, stale, or invalid device timestamps on core " + std::to_string(core));
        previous_ends[core] = end;
        first = std::min(first, start);
        last = std::max(last, end);
      }
      receipts.push_back(stamps);
      times.push_back((last - first) * (1.0e6 / device_tick_hz));
#endif
#else
      auto start = std::chrono::steady_clock::now();
      launch();
      auto stop = std::chrono::steady_clock::now();
      times.push_back(std::chrono::duration<double, std::micro>(stop-start).count());
#endif
    }
    // Also check the last measured launch, to catch stateful repeated-run bugs.
    fprintf(stderr, "TPU_BENCH_PHASE=final_output\n");
    for (size_t i = 0; i < device.size(); ++i) {
      if (filenames[i] == "@workspace") continue;
      check(tpuRtMemcpyD2S(host[i].data(), device[i], host[i].size()), "final D2H");
      std::ofstream file(filenames[i] + ".final", std::ios::binary);
      file.write(host[i].data(), host[i].size());
    }
#ifdef BENCH_DEVICE_CLOCK
    auto print_per_core = [&](int offset, int fields) {
      printf("[");
      for (size_t i = 0; i < receipts.size(); ++i) {
        printf("%s[", i ? "," : "");
        for (int core = 0; core < core_count(); ++core) {
          const auto *ticks = receipts[i].data() + core * 8 + offset;
          printf("%s[", core ? "," : "");
          for (int field = 0; field < fields; ++field)
            printf("%s%llu", field ? "," : "", (unsigned long long)ticks[field]);
          printf("]");
        }
        printf("]");
      }
      printf("]");
    };
    printf("TPU_BENCH_DEVICE_TIMING={\"source\":\"device RISC-V time CSR\",\"tick_hz\":%llu,\"samples\":", device_tick_hz);
    print_per_core(0, 2);
#ifdef BENCH_COLLECT_BARRIER
    printf(",\"barriers\":");
    print_per_core(2, 2);
    printf(",\"frequency_reference\":");
    print_per_core(4, 3);
#endif
    printf("}\nTPU_BENCH_DEVICE_SAMPLES_US=[");
#else
    printf("TPU_BENCH_SAMPLES_US=[");
#endif
    for (size_t i=0; i<times.size(); ++i) printf("%s%.9f", i ? "," : "", times[i]);
    printf("]\n");
    if (argc > 5 && std::string(argv[5]) == "1") {
      auto handle=tpudnnHandleFromStream(0,stream,tpu_module);
      if (!handle) throw std::runtime_error("profile handle");
      check(tpudnnEnableProfile(handle,1000000,0),"profile enable");
      heartbeat();
      launch();
      check(tpudnnDisableProfile(handle),"profile disable");
      tpudnnDestroy(handle);
    }
    release();
    return 0;
  } catch (const std::exception &error) {
    fprintf(stderr, "TPU_BENCH_ERROR=%s\n", error.what());
    return 1;
  }
}
