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

record_newton() (
    n=4000
    ./boundary_b3 --thomas 100 "$n" "$work/newton-baseline.csv" > /dev/null
    ./boundary_b3_trace --thomas 100 "$n" "$work/newton-final.csv" > /dev/null 2> "$work/newton.trace"
    diff=$(compare_profiles "$work/newton-baseline.csv" "$work/newton-final.csv")
    printf 'a=100, N=%s, Newton trace: max difference %s\n' "$n" "$diff"
    awk -F, -v n="$n" -v metrics=results/cn_newton_iterations.csv -v profiles=results/cn_newton_profiles.csv '
        BEGIN {
            print "iteration,correction_inf,residual_inf" > metrics
            print "iteration,x,y" > profiles
        }
        $1 == "iteration" {
            printf "%d,%s,%s\n", $2, ($2 == 0 ? "" : $3), $4 > metrics
        }
        $1 == "node" {
            x = 10 * (2 * $3 - n) / n
            if (x >= -0.6 && x <= 0.6)
                printf "%d,%.12g,%s\n", $2, x, $4 > profiles
        }
    ' "$work/newton.trace"
    LC_ALL=C.UTF-8 gnuplot plot_newton_cn.gp
)

if [ "${1:-}" = newton ]; then
    record_newton
    exit
fi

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

# Verify the same grid and branch, including the largest grid in the sweep.
./boundary_b3 --thomas 1000000 200000 "$work/thomas.csv" > /dev/null
diff=$(compare_profiles "$work/thomas.csv" results/profile_1000000.csv)
printf 'a=1000000, N=200000, p=50: max difference %s\n' "$diff"

run_timer()
{
    row=$(./boundary_b3 "$@")
    printf '%s\n' "$row" | awk -F, 'NR == 2 && $13 > 0 { print $13; found = 1 }
        END { if (!found) exit 1 }'
}

measure_scaling() (
    n=$1
    runs=$2
    scaling_file=$3
    median_line=$(( (runs + 1) / 2 ))

    ./boundary_b3 --thomas 400 "$n" "$work/thomas.csv" > /dev/null
    for threads in 1 2 4 8; do
        ./boundary_b3 400 "$threads" "$n" "$work/reduction.csv" > /dev/null
        diff=$(compare_profiles "$work/thomas.csv" "$work/reduction.csv")
        printf 'a=400, N=%s, p=%s: max difference %s\n' "$n" "$threads" "$diff"
    done

    # Rotate the order so every configuration can run first in a round.
    set -- thomas 1 2 4 8
    trial=0
    while [ "$trial" -lt "$runs" ]; do
        for method do
            if [ "$method" = thomas ]; then
                run_timer --thomas 400 "$n"
            else
                run_timer 400 "$method" "$n"
            fi >> "$work/$n-$method.times"
        done
        first=$1
        shift
        set -- "$@" "$first"
        trial=$((trial + 1))
    done

    thomas=$(sort -g "$work/$n-thomas.times" | sed -n "${median_line}p")
    printf '%s\n' 'threads,median_seconds,speedup,efficiency,thomas_seconds,speedup_vs_thomas,efficiency_vs_thomas' > "$scaling_file"
    for threads in 1 2 4 8; do
        median=$(sort -g "$work/$n-$threads.times" | sed -n "${median_line}p")
        if [ "$threads" -eq 1 ]; then
            baseline=$median
        fi
        awk -v p="$threads" -v t="$median" -v t1="$baseline" -v tt="$thomas" \
            'BEGIN {
                printf "%d,%.9g,%.6f,%.6f,%.9g,%.6f,%.6f\n", p, t, t1/t, t1/(p*t), tt, tt/t, tt/(p*t)
            }' >> "$scaling_file"
    done
)

measure_scaling 4000 9 results/scaling.csv
measure_scaling 32000 21 results/scaling_32000.csv

LC_ALL=C.UTF-8 gnuplot plot.gp
record_newton
