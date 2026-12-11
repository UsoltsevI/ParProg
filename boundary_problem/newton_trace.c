#include <stdio.h>

void trace_newton(const double *y, int n, int iteration, double correction, double norm)
{
    fprintf(stderr, "iteration,%d,%.17g,%.17g\n", iteration, correction, norm);
    for (int i = 0; i <= n; ++i)
        fprintf(stderr, "node,%d,%d,%.17g\n", iteration, i, y[i]);
}
