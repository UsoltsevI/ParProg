#include <mpi.h>
#include <stdlib.h>

#include "reference.h"

static int rows_before(int rank, int size)
{
    int remainder = ISIZE % size;
    return rank * (ISIZE / size) + (rank < remainder ? rank : remainder);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int start = rows_before(rank, size);
    int rows = rows_before(rank + 1, size) - start;
    int storage_rows = rank == 0 ? ISIZE : rows;
    double (*a)[JSIZE] = malloc((size_t)(storage_rows > 0 ? storage_rows : 1)
                               * sizeof(*a));
    int *counts = NULL;
    int *displacements = NULL;
    if (rank == 0) {
        counts = malloc((size_t)size * sizeof(*counts));
        displacements = malloc((size_t)size * sizeof(*displacements));
    }
    if (a == NULL || (rank == 0 && (counts == NULL || displacements == NULL))) {
        perror("malloc");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }

    init_rows(a, start, rows);
    MPI_Barrier(MPI_COMM_WORLD);
    double begin = MPI_Wtime();
    transform_rows(a, rows);
    double elapsed = MPI_Wtime() - begin;

    double max_elapsed;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("reference_mpi time = %.6f s\n", max_elapsed);
        for (int p = 0; p < size; ++p) {
            int offset = rows_before(p, size);
            counts[p] = (rows_before(p + 1, size) - offset) * JSIZE;
            displacements[p] = offset * JSIZE;
        }
    }
    MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : a, rows * JSIZE, MPI_DOUBLE,
                a, counts, displacements, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int failed = rank == 0 ? write_result(a) : 0;
    free(displacements);
    free(counts);
    free(a);
    MPI_Finalize();
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
