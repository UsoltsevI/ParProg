#!/usr/bin/env bash
# Build, compare result files and measure each configuration three times.
set -euo pipefail
export LC_ALL=C

src=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:-$src/timings.csv}")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"

flags=(-O2 -DISIZE=5000 -DJSIZE=5000)
mpi=(mpirun --oversubscribe)

gcc "${flags[@]}" "$src/reference.c" -lm -o ref_seq
gcc "${flags[@]}" -fopenmp "$src/reference.c" -lm -o ref_omp
mpicc "${flags[@]}" "$src/reference_mpi.c" -lm -o ref_mpi
for task in 1 2 3; do
    gcc "${flags[@]}" "$src/task${task}z_seq.c" -lm -o "${task}z_seq"
done
mpicc "${flags[@]}" "$src/task1z_par.c" -lm -o 1z_par
for task in 2 3; do
    gcc "${flags[@]}" -fopenmp "$src/task${task}z_par.c" -lm -o "${task}z_par"
done

./ref_seq
mv result.txt expected.txt
"${mpi[@]}" -np 4 ./ref_mpi
cmp expected.txt result.txt
OMP_NUM_THREADS=4 ./ref_omp
cmp expected.txt result.txt

for task in 1 2 3; do
    "./${task}z_seq"
    mv result.txt expected.txt
    if [[ $task == 1 ]]; then
        "${mpi[@]}" -np 4 ./1z_par
    else
        OMP_NUM_THREADS=4 "./${task}z_par"
    fi
    cmp expected.txt result.txt
done
printf 'Все выходные файлы совпали с последовательными версиями при p=4.\n' >&2

# The programs still write their results, outside the measured interval.
ln -sf /dev/null result.txt
printf 'task,p,time_s\n' > timings.csv

measure() {
    local task=$1 workers=$2 line seconds
    shift 2
    local samples=()
    for _ in 1 2 3; do
        line=$("$@")
        if [[ ! $line =~ time\ =\ ([0-9]+\.[0-9]+)\ s ]]; then
            printf 'В выводе программы нет времени: %s\n' "$line" >&2
            return 1
        fi
        samples+=("${BASH_REMATCH[1]}")
    done
    seconds=$(printf '%s\n' "${samples[@]}" | sort -n | head -n 1)
    printf '%s,%s,%s\n' "$task" "$workers" "$seconds" | tee -a timings.csv
}

for task in ref 1z 2z 3z; do
    measure "${task}_seq" 1 "./${task}_seq"
    for p in 1 2 4 8; do
        case $task in
            ref)
                measure ref_mpi "$p" "${mpi[@]}" -np "$p" ./ref_mpi
                measure ref_omp "$p" env OMP_NUM_THREADS="$p" ./ref_omp
                ;;
            1z) measure 1z_par "$p" "${mpi[@]}" -np "$p" ./1z_par ;;
            *) measure "${task}_par" "$p" env OMP_NUM_THREADS="$p" "./${task}_par" ;;
        esac
    done
done
cp timings.csv "$out"
