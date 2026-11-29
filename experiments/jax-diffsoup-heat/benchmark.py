"""Measure one JIDA solve and all parameter directions in a fresh Linux process."""

import argparse
import json
import os
import resource
import statistics
import subprocess
from contextlib import contextmanager
from importlib.metadata import version
from tempfile import TemporaryFile
from time import perf_counter

import jax
import numpy as np
from check_solution import observation, reference_comparison


@contextmanager
def monitor_device(linear, report):
    if linear == "klu":
        yield
        return
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device or "," in device:
        raise ValueError("pin the benchmark to one GPU with CUDA_VISIBLE_DEVICES")
    with TemporaryFile(mode="w+") as samples:
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                device,
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
            ],
            stdout=samples,
        )
        try:
            yield
        finally:
            monitor.terminate()
            monitor.wait()
        samples.seek(0)
        readings = []
        for line in samples:
            pid, _, mib = line.strip().partition(",")
            if pid.strip() == str(os.getpid()) and mib.strip().isdigit():
                readings.append(int(mib))
        if not readings:
            raise RuntimeError("nvidia-smi returned no memory readings for this PID")
        report["sampled_process_device_peak_mib"] = max(readings)
        report["process_device_memory_samples"] = len(readings)


def benchmark(case, cells, linear, repeats):
    if cells < 2 or repeats < 1:
        raise ValueError("use at least two cells per axis and one warm repetition")
    report = {}
    with monitor_device(linear, report):
        start = perf_counter()
        device = jax.devices()[0]
        if device.platform != {"klu": "cpu", "cudss": "gpu"}[linear]:
            raise RuntimeError(f"{linear} cannot be benchmarked on {device}")
        run, theta, xy, ts = observation(case, cells, linear)
        directional = jax.jit(lambda p, d: jax.jvp(run, (p,), (d,), has_aux=True))
        directions = np.eye(len(theta))
        setup = perf_counter() - start

        def sample():
            # Start at host parameters, synchronize all directions, then copy
            # complete output fields and sensitivities back to the host.
            t0 = perf_counter()
            results = [directional(theta, d) for d in directions]
            jax.block_until_ready(results)
            synchronized = perf_counter() - t0
            host = jax.device_get(results)
            total = perf_counter() - t0
            if not all(bool(ok) for _, _, ok in host):
                raise RuntimeError("diff-soup returned an unsuccessful solution")
            errors, limits = reference_comparison(
                case, theta, xy, ts, host[0][0], [r[1] for r in host]
            )
            if (errors > limits).any():
                raise ArithmeticError(f"benchmark accuracy target exceeded: {errors}")
            return synchronized, total, errors, limits

        cold_sync, cold_total, errors, limits = sample()
        warm_sync, warm_total = [], []
        for _ in range(repeats):
            synchronized, total, warm_errors, _ = sample()
            warm_sync.append(synchronized)
            warm_total.append(total)
            errors = np.maximum(errors, warm_errors)
        memory = device.memory_stats() or {}
        report.update(
            case=case,
            cells_per_axis=cells,
            free_dofs=len(xy),
            output_times_s=ts.tolist(),
            parameters=theta.tolist(),
            solver=f"JIDA/{linear}",
            precision="float64",
            rtol=1e-9 / cells,
            atol=1e-11 / cells,
            jax=version("jax"),
            diff_soup=version("diff-soup"),
            device=device.device_kind,
            allowed_host_cpus=sorted(os.sched_getaffinity(0)),
            setup_s=setup,
            cold_synchronized_s=cold_sync,
            cold_including_transfers_s=cold_total,
            time_to_first_result_s=setup + cold_total,
            warm_repetitions=repeats,
            persistent_compilation_cache_enabled=jax.config.jax_enable_compilation_cache,
            warm_synchronized_samples_s=warm_sync,
            warm_including_transfers_samples_s=warm_total,
            warm_synchronized_s=statistics.median(warm_sync),
            warm_including_transfers_s=statistics.median(warm_total),
            max_spatial_error_by_time=errors.tolist(),
            max_spatial_error_limits=limits.tolist(),
            max_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024,
            jax_allocator_peak_bytes=memory.get("peak_bytes_in_use"),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["A", "B"])
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--linear", choices=["klu", "cudss"], required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    jax.config.update("jax_enable_compilation_cache", False)
    print(json.dumps(benchmark(args.case, args.cells, args.linear, args.repeats), allow_nan=False))
