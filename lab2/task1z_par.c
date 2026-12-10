#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef ISIZE
#define ISIZE 1000
#endif
#ifndef JSIZE
#define JSIZE 1000
#endif

#if ISIZE < 1 || JSIZE < 1
#error Matrix dimensions must be positive
#endif

typedef struct {
    int row;
    int column;
    int length;
} Chain;

static int build_chains(Chain *chains, int top_rows, int left_columns)
{
    int count = 0;
    for (int i = 0; i < ISIZE; ++i) {
        int seeds = i < top_rows ? JSIZE : left_columns;
        for (int j = 0; j < seeds; ++j) {
            int row_steps = (ISIZE - 1 - i) / 2;
            int column_steps = (JSIZE - 1 - j) / 4;
            int steps = row_steps < column_steps ? row_steps : column_steps;
            chains[count++] = (Chain){i, j, steps + 1};
        }
    }
    return count;
}

static int write_result(const Chain *chains, int chain_count, const double *values)
{
    double (*matrix)[JSIZE] = malloc((size_t)ISIZE * sizeof(*matrix));
    if (matrix == NULL) {
        perror("malloc");
        return EXIT_FAILURE;
    }

    int offset = 0;
    for (int k = 0; k < chain_count; ++k) {
        Chain chain = chains[k];
        for (int step = 0; step < chain.length; ++step) {
            matrix[chain.row + 2 * step][chain.column + 4 * step] = values[offset++];
        }
    }

    FILE *result = fopen("result.txt", "w");
    if (result == NULL) {
        perror("result.txt");
        free(matrix);
        return EXIT_FAILURE;
    }
    for (int i = 0; i < ISIZE; ++i) {
        for (int j = 0; j < JSIZE; ++j) {
            fprintf(result, "%f ", matrix[i][j]);
        }
        fputc('\n', result);
    }

    int failed = ferror(result);
    if (fclose(result) == EOF || failed) {
        fprintf(stderr, "Could not write result.txt\n");
        failed = 1;
    }
    free(matrix);
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    size_t matrix_size = (size_t)ISIZE * JSIZE;
    if (matrix_size > INT_MAX || matrix_size > SIZE_MAX / sizeof(double)) {
        if (rank == 0) {
            fprintf(stderr, "Matrix is too large for MPI_Gatherv\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    const int top_rows = ISIZE < 2 ? ISIZE : 2;
    const int left_columns = JSIZE < 4 ? JSIZE : 4;
    int seed_count = top_rows * JSIZE + (ISIZE - top_rows) * left_columns;
    Chain *chains = calloc((size_t)seed_count, sizeof(*chains));
    int *counts = malloc((size_t)size * sizeof(*counts));
    int *displacements = malloc((size_t)size * sizeof(*displacements));
    if (chains == NULL || counts == NULL || displacements == NULL) {
        perror("malloc");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }
    int chain_count = build_chains(chains, top_rows, left_columns);

    int next_chain = 0;
    int assigned = 0;
    int first_chain = 0;
    int end_chain = 0;
    for (int p = 0; p < size; ++p) {
        int first = next_chain;
        displacements[p] = assigned;
        int target = (int)((long long)matrix_size * (p + 1) / size);
        while (next_chain < chain_count && assigned < target) {
            assigned += chains[next_chain++].length;
        }
        counts[p] = assigned - displacements[p];
        if (p == rank) {
            first_chain = first;
            end_chain = next_chain;
        }
    }

    size_t storage_size = rank == 0 ? matrix_size : (size_t)counts[rank];
    double *values = malloc((storage_size > 0 ? storage_size : 1) * sizeof(*values));
    if (values == NULL) {
        perror("malloc");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }

    int offset = 0;
    for (int k = first_chain; k < end_chain; ++k) {
        Chain chain = chains[k];
        for (int step = 0; step < chain.length; ++step) {
            values[offset++] = 10.0 * (chain.row + 2 * step) + chain.column + 4 * step;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    offset = 0;
    for (int k = first_chain; k < end_chain; ++k) {
        double value = values[offset++];
        for (int step = 1; step < chains[k].length; ++step) {
            value = sin(4.0 * value);
            values[offset++] = value;
        }
    }

    double elapsed = MPI_Wtime() - start;
    double max_elapsed;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("task1z_par time = %.6f s (np=%d)\n", max_elapsed, size);
    }

    MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : values, counts[rank], MPI_DOUBLE,
                values, counts, displacements, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    int status = rank == 0 ? write_result(chains, chain_count, values) : EXIT_SUCCESS;

    free(values);
    free(displacements);
    free(counts);
    free(chains);
    MPI_Finalize();
    return status;
}
