#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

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
    struct timespec ts1, ts2;
    double dt;

    for (i = 0; i < ISIZE; i++) {
        for (j = 0; j < JSIZE; j++) {
            a[i][j] = 10 * i + j;
            b[i][j] = 0;
        }
    }

    /* начало измерения времени */
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    for (i = 0; i < ISIZE; i++) {
        for (j = 0; j < JSIZE; j++) {
            a[i][j] = sin(0.1 * a[i][j]);
        }
    }
    for (i = 1; i < ISIZE; i++) {
        for (j = 0; j < JSIZE - 2; j++) {
            b[i][j] = a[i - 1][j + 2] * 1.5;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &ts2);
    dt = (ts2.tv_sec - ts1.tv_sec) + (ts2.tv_nsec - ts1.tv_nsec) * 1e-9;
    /* окончание измерения времени */

    printf("task3z_seq time = %.6f s\n", dt);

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