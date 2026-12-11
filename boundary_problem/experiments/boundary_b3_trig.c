#include <math.h>
#include <stddef.h>

static const double pi = 3.14159265358979323846;
static const double boundary = 1.41421356237309504880;

#ifdef B3_ONE_COSINE
static double trig_value(double phase, double adjustment)
{
    double amplitude = 1.7 + adjustment;
    double q = 0.089430531071 - 0.122368002542 * adjustment;
    double c = cos(phase);
    double p = 1.0 - q;

    /* Sum the geometric series of odd harmonics and correct its first term. */
    double correction = q / (1.0 + q);
    double scale = 1.0 / p - correction;
    double shape = p / (p * p + 4.0 * q * (1.0 - c * c)) - correction;
    return amplitude * c * shape / scale;
}
#else
/* First five cosine harmonics and their amplitude slopes at A = 1.7. */
static const struct {
    double coefficient;
    double slope;
} harmonics[] = {
    {1.535782635223,  1.142611431715},
    {0.149521824203, -0.109703915604},
    {0.013381303780, -0.028166245579},
    {0.001196703894, -0.004156435613},
    {0.000107021870, -0.000518150580},
};

static double trig_value(double phase, double adjustment)
{
    double value = 0.0;
    for (size_t j = 0; j < sizeof(harmonics) / sizeof(*harmonics); ++j) {
        double coefficient = harmonics[j].coefficient + adjustment * harmonics[j].slope;
        value += coefficient * cos((2.0 * j + 1.0) * phase);
    }
    return value;
}
#endif

void trig_initial_guess(double *y, int n, double a)
{
    double scale = sqrt(a);
    /* Linearize the period count at A = 1.7, then round to a whole period. */
    double nominal_periods = 1.574097149735 * scale - 0.070480868327;
    double periods = round(nominal_periods);
    double period_slope = 2.071230379708 * scale - 0.142614734518;
    double adjustment = (periods - nominal_periods) / period_slope;

    /* Match the boundary value on the descending quarter of the last wave. */
    double low = 0.0;
    double high = pi / 2.0;
    for (int i = 0; i < 50; ++i) {
        double mid = 0.5 * (low + high);
        if (trig_value(mid, adjustment) > boundary)
            low = mid;
        else
            high = mid;
    }
    double end_phase = 2.0 * pi * periods + 0.5 * (low + high);
    y[0] = boundary;
    y[n] = boundary;
    for (int i = 1; i < n; ++i) {
        double position = (2.0 * i - n) / n;
        y[i] = trig_value(end_phase * position, adjustment);
    }
}
