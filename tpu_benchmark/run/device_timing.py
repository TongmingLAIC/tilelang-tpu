"""Validate the device clock interval of each serial, possibly multi-core launch."""
import math


def validate_device_samples(timing, samples_us, cores, repeats):
    if not isinstance(timing, dict) or timing.get("source") != "device RISC-V time CSR":
        raise ValueError("unrecognized device clock source")
    frequency = timing.get("tick_hz")
    stamps = timing.get("samples")
    if type(frequency) is not int or frequency != 50_000_000:
        raise ValueError("device RISC-V time CSR must use its calibrated 50 MHz timebase")
    if not isinstance(stamps, list) or len(stamps) != repeats or len(samples_us) != repeats:
        raise ValueError("device sample count differs from the requested launch count")

    previous_end = 0
    for sample, intervals in zip(samples_us, stamps, strict=True):
        if not isinstance(intervals, list) or len(intervals) != cores or cores < 1:
            raise ValueError("missing device timestamps for a participating core")
        for pair in intervals:
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(tick) is not int for tick in pair)
                    or not 0 < pair[0] < pair[1]):
                raise ValueError("invalid per-core device timestamps")
        start = min(pair[0] for pair in intervals)
        stop = max(pair[1] for pair in intervals)
        if start < previous_end:
            raise ValueError("device timestamps went backwards across serial launches")
        previous_end = stop
        duration_us = (stop - start) * 1_000_000 / frequency
        if not math.isclose(sample, duration_us, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("reported device time differs from its first-to-last core timestamps")
