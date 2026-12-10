#ifndef LAB2_REFERENCE_H
#define LAB2_REFERENCE_H

#include <math.h>
#include <stdio.h>

#ifndef ISIZE
#define ISIZE 1000
#endif
#ifndef JSIZE
#define JSIZE 1000
#endif

static void init_rows(double (*a)[JSIZE], int start, int rows)
{
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < JSIZE; ++j) {
            a[i][j] = 10.0 * (start + i) + j;
        }
    }
}

static void transform_rows(double (*a)[JSIZE], int rows)
{
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < JSIZE; ++j) {
            a[i][j] = sin(2.0 * a[i][j]);
        }
    }
}

static int write_result(double (*a)[JSIZE])
{
    FILE *result = fopen("result.txt", "w");
    if (result == NULL) {
        perror("result.txt");
        return 1;
    }

    for (int i = 0; i < ISIZE; ++i) {
        for (int j = 0; j < JSIZE; ++j) {
            fprintf(result, "%f ", a[i][j]);
        }
        fputc('\n', result);
    }

    int failed = ferror(result);
    if (fclose(result) == EOF || failed) {
        fprintf(stderr, "Could not write result.txt\n");
        return 1;
    }
    return 0;
}

#endif
