#!/usr/bin/env python3
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

folder = Path(__file__).resolve().parent
timings = defaultdict(dict)
with (folder / "timings.csv").open(newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        timings[row["task"]][int(row["p"])] = float(row["time_s"])

figures = [
    ("Эталонная задача", "ref_seq", [("ref_mpi", "MPI"), ("ref_omp", "OpenMP")], "reference_plot.png"),
    ("Задача 1з", "1z_seq", [("1z_par", "MPI")], "task1z_plot.png"),
    ("Задача 2з", "2z_seq", [("2z_par", "OpenMP")], "task2z_plot.png"),
    ("Задача 3з", "3z_seq", [("3z_par", "OpenMP")], "task3z_plot.png"),
]

for title, baseline, series, filename in figures:
    fig, (speedup_ax, efficiency_ax) = plt.subplots(
        1, 2, figsize=(10, 3.5), layout="constrained"
    )
    fig.suptitle(title, fontweight="bold")
    for run, label in series:
        workers = sorted(timings[run])
        speedup = [timings[baseline][1] / timings[run][p] for p in workers]
        efficiency = [s / p for s, p in zip(speedup, workers)]
        speedup_ax.plot(workers, speedup, marker="o", label=label)
        efficiency_ax.plot(workers, efficiency, marker="o", label=label)

    speedup_ax.set_ylabel("Ускорение S")
    speedup_ax.axhline(1, color="gray", linestyle="--", linewidth=1)
    efficiency_ax.set_ylabel("Эффективность E")
    efficiency_ax.axhline(1, color="gray", linestyle="--", linewidth=1)
    efficiency_ax.yaxis.set_major_formatter(PercentFormatter(1))

    for ax in (speedup_ax, efficiency_ax):
        ax.set_xlabel("Число исполнителей p")
        ax.set_xticks(workers)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend(loc="best")

    fig.savefig(folder / filename, dpi=145)
    plt.close(fig)
