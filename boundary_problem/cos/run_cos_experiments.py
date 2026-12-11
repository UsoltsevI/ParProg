#!/usr/bin/env python3
import csv
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
CN = ROOT.parent / "cn" / "boundary_b3"
GRID = 4000
TIMING_A = 100
WORKERS = (1, 2, 4, 8)
SWEEP = ((100, 2, 2000), (400, 4, 4000), (1000, 2, 6326), (10000, 5, 20000),
         (100000, 16, 63246), (1000000, 50, 200000))
NORMAL = "boundary_b3_cos"
TRACE = "boundary_b3_cos_trace"
ENV = dict(os.environ, LC_ALL="C")
ENV.setdefault("OMP_WAIT_POLICY", "PASSIVE")
TIMING_ENV = dict(os.environ, LC_ALL="C")
TIMING_ENV.setdefault("OMP_WAIT_POLICY", "ACTIVE")
TIMING_ENV.setdefault("GOMP_SPINCOUNT", "50000")
TIMING_ENV.setdefault("OMP_PLACES", "threads")
TIMING_ENV.setdefault("OMP_PROC_BIND", "spread")


def run(binary, *args, env=ENV):
    result = subprocess.run(
        [ROOT / binary, *map(str, args)], check=True, capture_output=True,
        text=True, env=env,
    )
    return next(csv.DictReader(result.stdout.splitlines())), result.stderr


def write_csv(path, header, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def read_profile(path, column="y"):
    with path.open(newline="") as file:
        return [(float(r["x"]), float(r[column])) for r in csv.DictReader(file)]


def profile_difference(actual, baseline):
    if len(actual) != len(baseline) or any(row[0] != ref[0] for row, ref in zip(actual, baseline)):
        raise ValueError("Profiles use different grids")
    return max(abs(row[1] - ref[1]) for row, ref in zip(actual, baseline))


def compare_profile(actual, baseline):
    difference = profile_difference(actual, baseline)
    if difference > 1e-9:
        raise ValueError(f"Different solutions: {difference:.3e}")
    return difference


def parameter_sweep(work, output):
    rows = []
    boundary_profiles = []
    for a, p, n in SWEEP:
        profile = work / "sweep-cos.csv"
        thomas_profile = work / "sweep-thomas.csv"
        cn_profile = work / "sweep-cn.csv"
        stats, _ = run(NORMAL, a, p, n, profile)
        run(NORMAL, "--thomas", a, n, thomas_profile)
        cn_stats, _ = run(CN, a, p, n, cn_profile)
        actual = read_profile(profile)
        thomas_difference = compare_profile(actual, read_profile(thomas_profile))
        periods = sum(x >= 0 and y >= 0 > next_y
                      for (x, y), (_, next_y) in zip(actual, actual[1:]))
        cn_periods = int(cn_stats["periods_per_half"])
        error = cn_difference = ""
        if periods == cn_periods:
            error = profile_difference(actual, read_profile(cn_profile, "y_reference"))
            cn_difference = compare_profile(actual, read_profile(cn_profile))
        rows.append((a, p, n, periods, cn_periods, stats["iterations"], stats["residual_inf"],
                     thomas_difference, error, cn_difference))
        if a == 100:
            shutil.copyfile(profile, output / "cos_profile_100.csv")
        if a in (100, 1000000):
            for x, y in actual:
                distance = math.sqrt(a) * (10.0 - x)
                if 0.0 <= distance <= 13.0:
                    boundary_profiles.append((a, distance, y))

    write_csv(output / "cos_sweep.csv",
              ("a", "threads", "intervals", "periods_per_half", "cn_periods_per_half",
               "iterations", "residual_inf", "max_difference_vs_thomas",
               "error_inf", "max_difference_vs_cn_start"), rows)
    write_csv(output / "cos_boundary_profiles.csv",
              ("a", "scaled_distance", "y"), boundary_profiles)


def grid_convergence(work, output):
    rows = []
    previous_error = None
    profile = work / "grid-cos.csv"
    cn_profile = work / "grid-cn.csv"
    for n in (2000, 4000, 8000, 16000):
        stats, _ = run(NORMAL, 100, 4, n, profile)
        run(CN, 100, 4, n, cn_profile)
        actual = read_profile(profile)
        error = profile_difference(actual, read_profile(cn_profile, "y_reference"))
        difference = compare_profile(actual, read_profile(cn_profile))
        order = "" if previous_error is None else math.log2(previous_error / error)
        rows.append((n, stats["h"], stats["iterations"], stats["residual_inf"], error, order,
                     difference))
        previous_error = error
    write_csv(output / "cos_convergence.csv",
              ("intervals", "h", "iterations", "residual_inf", "error_inf", "order",
               "max_difference_vs_cn_start"), rows)


def check_and_measure(work, output):
    thomas_file = work / "thomas.csv"
    reduction_file = work / "reduction.csv"
    cn_profile = work / "timing-cn.csv"
    run(NORMAL, "--thomas", TIMING_A, GRID, thomas_file, env=TIMING_ENV)
    baseline = read_profile(thomas_file)
    run(CN, "--thomas", TIMING_A, GRID, cn_profile)
    compare_profile(baseline, read_profile(cn_profile))
    differences = {}
    for p in WORKERS:
        run(NORMAL, TIMING_A, p, GRID, reduction_file, env=TIMING_ENV)
        differences[p] = compare_profile(read_profile(reduction_file), baseline)

    configurations = [("--thomas", TIMING_A, GRID)]
    configurations.extend((TIMING_A, p, GRID) for p in WORKERS)
    samples = [[] for _ in configurations]
    # The profile checks above also serve as warm-up runs.
    for trial in range(15):
        for offset in range(len(configurations)):
            i = (trial + offset) % len(configurations)
            stats, _ = run(NORMAL, *configurations[i], env=TIMING_ENV)
            samples[i].append(float(stats["seconds"]))

    t_thomas, *t_reduction = (median(values) for values in samples)
    rows = []
    for p, elapsed in zip(WORKERS, t_reduction):
        speedup = t_thomas / elapsed
        rows.append((p, 1000 * t_thomas, 1000 * elapsed, speedup, speedup / p,
                     t_reduction[0] / elapsed, differences[p]))
    write_csv(output / "cos_scaling.csv",
              ("threads", "thomas_ms", "reduction_ms", "speedup_vs_thomas",
               "efficiency_vs_thomas", "speedup_vs_reduction1", "max_profile_difference"),
              rows)


def trace_iterations(work, output):
    normal_profile = work / "trace-baseline.csv"
    run(NORMAL, "--thomas", 100, GRID, normal_profile)
    baseline = read_profile(normal_profile)
    cn_profile = work / "trace-cn.csv"
    run(CN, "--thomas", 100, GRID, cn_profile)
    reference = read_profile(cn_profile, "y_reference")
    trace_profile = work / "trace.csv"
    stats, trace = run(TRACE, "--thomas", 100, GRID, trace_profile)
    compare_profile(read_profile(trace_profile), baseline)

    metrics = {}
    profiles = {}
    for kind, step, first, second in csv.reader(trace.splitlines()):
        step = int(step)
        if kind == "attempt":
            metrics.clear()
            profiles.clear()
        elif kind == "iteration":
            metrics[step] = (float(first), float(second))
        elif kind == "node":
            profiles.setdefault(step, {})[int(first)] = float(second)
        else:
            raise ValueError(f"Unknown trace record: {kind}")

    snapshots = []
    iterations = []
    for step in range(int(stats["iterations"]) + 1):
        nodes = profiles[step]
        if len(nodes) != len(baseline):
            raise ValueError(f"Incomplete profile at iteration {step}")
        correction, residual = metrics[step]
        error = 0.0
        for i, (x, reference_value) in enumerate(reference):
            y = nodes[i]
            error = max(error, abs(y - reference_value))
            snapshots.append((step, x, y, reference_value))
        iterations.append((step, correction if step else "", residual, error))

    write_csv(output / "cos_iterations.csv",
              ("iteration", "correction_inf", "residual_inf", "error_inf"), iterations)
    write_csv(output / "cos_profiles.csv", ("iteration", "x", "y", "y_reference"), snapshots)


def main():
    with TemporaryDirectory() as temporary:
        work = Path(temporary)
        output = work / "results"
        output.mkdir()
        grid_convergence(work, output)
        check_and_measure(work, output)
        parameter_sweep(work, output)
        trace_iterations(work, output)
        subprocess.run(["gnuplot", ROOT / "plot_cos.gp"], cwd=work, check=True,
                       env=dict(ENV, LC_ALL="C.UTF-8"))
        results = ROOT / "results"
        results.mkdir(exist_ok=True)
        for artifact in output.iterdir():
            shutil.copyfile(artifact, results / artifact.name)


if __name__ == "__main__":
    main()
