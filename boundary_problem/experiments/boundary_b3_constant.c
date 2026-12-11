#include <math.h>

void constant_initial_guess(double *y, int n, double a)
{
    (void)a;
    const double boundary = sqrt(2.0);
#ifdef B3_CONSTANT_AT_BOUNDARY
    const double interior = boundary;
#else
    const double interior = 0.0;
#endif

    y[0] = y[n] = boundary;
    for (int i = 1; i < n; ++i)
        y[i] = interior;
}
