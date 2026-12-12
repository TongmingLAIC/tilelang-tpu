/* SG2260E shares the RISC-V time CSR between participating cores. Each read
 * below is ordered with respect to emitted accelerator commands by the wrapper
 * and its final engine retirement. */
#ifndef USING_CMODEL
#include <stdint.h>
#ifdef BENCH_CALIBRATE_CLOCK
#include <time.h>
#endif

static inline uint64_t bench_device_ticks(void) {
  uint64_t ticks;
  __asm__ volatile("rdtime %0" : "=r"(ticks) :: "memory");
  return ticks;
}

static inline void bench_publish_clock(global_addr_t base, uint64_t begin, uint64_t end) {
  int core = tpu_core_index();
#ifdef BENCH_CALIBRATE_CLOCK
  uint64_t stamps[7] = {begin, end};
#else
  uint64_t stamps[2] = {begin, end};
#endif
  // Complete all participating cores' measured work before receipt-writing DMA.
  if (BENCH_DEVICE_CORES > 1) {
#ifdef BENCH_CALIBRATE_CLOCK
    stamps[2] = bench_device_ticks();
#endif
#ifdef TILELANG_TPU_RV
    rvt_sync_all();
    rvt_sync_i(0xdeadbeef, 0);
#else
    tpu_sync_all();
    tpu_poll();
#endif
#ifdef BENCH_CALIBRATE_CLOCK
    stamps[3] = bench_device_ticks();
#endif
  }
#ifdef BENCH_CALIBRATE_CLOCK
  // The OS clock is local to each core. Use differences on the same core to
  // verify tick frequency, and retain both bracketing reads to bound error.
  struct timespec ts;
  stamps[4] = bench_device_ticks();
  if (!clock_gettime(CLOCK_MONOTONIC, &ts))
    stamps[5] = (uint64_t)ts.tv_sec * UINT64_C(1000000000) + ts.tv_nsec;
  stamps[6] = bench_device_ticks();
#endif
  dim4 word = {1, 1, 1, 1};
#ifdef TILELANG_TPU_RV
  // Use the SDK DMA only after the measured RV work has retired.
  tpu_initialize();
#endif
  for (unsigned i = 0; i < sizeof(stamps) / sizeof(stamps[0]); ++i) {
    global_addr_t address = base + 64 * core + 8 * i;
    tpu_gdma_set_C_system(address, (scalar_t){.u32 = (uint32_t)stamps[i]}, &word, NULL, DT_UINT32);
    tpu_gdma_set_C_system(address + 4, (scalar_t){.u32 = (uint32_t)(stamps[i] >> 32)}, &word, NULL, DT_UINT32);
  }
  tpu_poll();
}
#endif
