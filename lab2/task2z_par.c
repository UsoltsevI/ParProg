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
 
int main(int argc, char **argv) {
    double (*a)[JSIZE] = malloc((size_t)ISIZE * JSIZE * sizeof(double));
    int i, j;
    FILE *ff;
    double t_start, t_end, dt;

    for (i = 0; i < ISIZE; i++) {
        for (j = 0; j < JSIZE; j++) {
            a[i][j] = 10 * i + j;
        }
    }

    t_start = omp_get_wtime();

    #pragma omp parallel
    {
        int ii;
        for (ii = 0; ii < ISIZE - 4; ii++) {
            #pragma omp for schedule(static)
            for (j = 0; j < JSIZE - 4; j++) {
                a[ii][j] = sin(0.1 * a[ii + 2][j + 4]);
            }
        }
    }

    t_end = omp_get_wtime();
    dt = t_end - t_start;
    printf("task2z_par threads=%d time = %.6f s\n", omp_get_max_threads(), dt);

    ff = fopen("result.txt", "w");
    for (i = 0; i < ISIZE; i++) {
        for (j = 0; j < JSIZE; j++) {
            fprintf(ff, "%f ", a[i][j]);
        }
        fprintf(ff, "\n");
    }
    fclose(ff);

    free(a);
    return 0;
}