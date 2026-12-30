"""Instrument a benchmark's device entry, after lowering both programming models."""
from pathlib import Path


def instrument(source, model, cores, calibration):
    """Bracket a single lowered entry, including the final engine retirement."""
    entry = "int main_kernel(const void * args) {\n"
    if source.count(entry) != 1:
        raise ValueError("device timing requires a single TileLang main_kernel entry")
    declarations, wrapper = source.split(entry)
    start, stop = (("tpu_initialize();", "tpu_poll();") if model == "tpukernel" else
                   ("rvt_kernel_start();", "rvt_sync_i(0xdeadbeef, 0);"))
    end = f"  {stop}\n  return 0;\n}}"
    if wrapper.count(start) != 1 or wrapper.count(end) != 1:
        raise ValueError(f"unrecognized {model} device lifecycle; cannot locate timing boundaries")
    before = "\n#ifndef USING_CMODEL\n  uint64_t begin_ticks = bench_device_ticks();\n#endif"
    after = """
#ifndef USING_CMODEL
  uint64_t end_ticks = bench_device_ticks();
  const uint64_t receipt_addr = *(const uint64_t *)(api + 1);
  bench_publish_clock(receipt_addr, begin_ticks, end_ticks);
#endif
  return 0;
}"""
    wrapper = wrapper.replace(start, start + before).replace(end, "  " + stop + after)
    header = Path(__file__).with_suffix(".h").read_text()
    return (declarations + f"#define BENCH_DEVICE_CORES {cores}\n" +
            ("#define BENCH_CALIBRATE_CLOCK 1\n" if calibration else "") + header + "\n" + entry +
            wrapper)
