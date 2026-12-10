#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#ifndef ISIZE
#define ISIZE 1000
#endif
#ifndef JSIZE
#define JSIZE 1000
#endif


int main(int argc, char **argv)
{
    double (*a)[JSIZE] = malloc((size_t)ISIZE * JSIZE * sizeof(double));
    double (*b)[JSIZE] = malloc((size_t)ISIZE * JSIZE * sizeof(double));
    int i, j;
    FILE *ff;
    double t_start, t_end, dt;

    for (i = 0; i < ISIZE; i++) {
        for (j = 0; j < JSIZE; j++) {
            a[i][j] = 10 * i + j;
            b[i][j] = 0;
        }
    }

    t_start = omp_get_wtime();

    #pragma omp parallel for collapse(2) schedule(static)
    for (i = 0; i < ISIZE; i++) {
        for (j = 0; j < JSIZE; j++) {
            a[i][j] = sin(0.1 * a[i][j]);
        }
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (i = 1; i < ISIZE; i++) {
        for (j = 0; j < JSIZE - 2; j++) {
            b[i][j] = a[i - 1][j + 2] * 1.5;
        }
    }

    t_end = omp_get_wtime();
    dt = t_end - t_start;
    printf("task3z_par threads=%d time = %.6f s\n", omp_get_max_threads(), dt);

    ff = fopen("result.txt", "w");
    for (i = 0; i < ISIZE; i++) {
        for (j = 0; j < JSIZE; j++) {
            fprintf(ff, "%f ", b[i][j]);
        }
        fprintf(ff, "\n");
    }
    fclose(ff);

    free(a);
    free(b);
    return 0;
}