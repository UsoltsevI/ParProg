#!/bin/sh
set -eu
cd "$(dirname "$0")"

: "${OMP_WAIT_POLICY:=PASSIVE}"
export OMP_WAIT_POLICY
export LC_ALL=C
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p results

append_row()
{
    output=$1
    shift
    row=$(./boundary_b3 "$@")
    printf '%s\n' "$row" | tail -n 1 >> "$output"
}

# These teams keep the automatic grid within 400..4000 internal nodes per thread.
./boundary_b3 100 2 0 results/profile_100.csv > results/sweep.csv
append_row results/sweep.csv 1000 2
append_row results/sweep.csv 10000 5
append_row results/sweep.csv 100000 16
append_row results/sweep.csv 1000000 50 0 results/profile_1000000.csv

./boundary_b3 100 4 2000 > results/convergence.csv
for n in 4000 8000 16000; do
    append_row results/convergence.csv 100 4 "$n"
done

compare_profiles()
{
    awk -F, -v tol=1e-9 '
        FNR == NR { x[FNR] = $1; y[FNR] = $2; count = FNR; next }
        FNR == 1 { next }
        {
            if (FNR > count || $1 != x[FNR]) failed = 1
            diff = $2 - y[FNR]
            if (diff < 0) diff = -diff
            if (diff > max) max = diff
        }
        END {
            if (failed || FNR != count || count < 2 || max > tol) {
                printf "Profile comparison failed (max difference %.3e)\n", max > "/dev/stderr"
                exit 1
            }
            printf "%.3e\n", max
        }' "$1" "$2"
}

# Verify the same grid and branch, including the largest grid in the sweep.
./boundary_b3 --thomas 1000000 200000 "$work/thomas.csv" > /dev/null
diff=$(compare_profiles "$work/thomas.csv" results/profile_1000000.csv)
printf 'a=1000000, N=200000, p=50: max difference %s\n' "$diff"

./boundary_b3 --thomas 400 4000 "$work/thomas.csv" > /dev/null
for threads in 1 2 4 8; do
    ./boundary_b3 400 "$threads" 4000 "$work/reduction.csv" > /dev/null
    diff=$(compare_profiles "$work/thomas.csv" "$work/reduction.csv")
    printf 'a=400, N=4000, p=%s: max difference %s\n' "$threads" "$diff"
done

run_timer()
{
    row=$(./boundary_b3 "$@")
    printf '%s\n' "$row" | awk -F, 'NR == 2 && $13 > 0 { print $13; found = 1 }
        END { if (!found) exit 1 }'
}

# Interleave configurations and take the median of nine samples per configuration.
for trial in 1 2 3 4 5 6 7 8 9; do
    run_timer --thomas 400 4000 >> "$work/thomas.times"
    for threads in 1 2 4 8; do
        run_timer 400 "$threads" 4000 >> "$work/reduction-$threads.times"
    done
done

median_time()
{
    sort -g "$1" | sed -n '5p'
}

thomas=$(median_time "$work/thomas.times")
printf '%s\n' 'threads,median_seconds,speedup,efficiency,thomas_seconds,speedup_vs_thomas,efficiency_vs_thomas' > results/scaling.csv
for threads in 1 2 4 8; do
    median=$(median_time "$work/reduction-$threads.times")
    if [ "$threads" -eq 1 ]; then
        baseline=$median
    fi
    awk -v p="$threads" -v t="$median" -v t1="$baseline" -v tt="$thomas" \
        'BEGIN {
            printf "%d,%.9g,%.6f,%.6f,%.9g,%.6f,%.6f\n", p, t, t1/t, t1/(p*t), tt, tt/t, tt/(p*t)
        }' >> results/scaling.csv
done

LC_ALL=C.UTF-8 gnuplot plot.gp
