#include <errno.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

enum {
    MIN_ROWS_PER_THREAD = 400,
    MAX_ROWS_PER_THREAD = 4000,
    MAX_NEWTON_ITERATIONS = 20
};

static const double max_scaled_step = 0.1;
static const double correction_tolerance = 1e-9;
static const double residual_tolerance = 1e-9;

typedef struct {
    double left, diagonal, right, rhs;
} Row;

static double nonlinearity(double y)
{
    return y * (1.0 - y * y);
}

static double residual(const double *y, int i, double weight)
{
    return (y[i - 1] - y[i]) + (y[i + 1] - y[i])
           - weight * (nonlinearity(y[i - 1]) + 10.0 * nonlinearity(y[i])
                       + nonlinearity(y[i + 1]));
}

static Row jacobian_row(const double *y, int i, int n, double weight)
{
    return (Row) {
        .left = i == 1 ? 0.0 : 1.0 - weight * (1.0 - 3.0 * y[i - 1] * y[i - 1]),
        .diagonal = -2.0 - 10.0 * weight * (1.0 - 3.0 * y[i] * y[i]),
        .right = i == n - 1 ? 0.0 : 1.0 - weight * (1.0 - 3.0 * y[i + 1] * y[i + 1]),
        .rhs = -residual(y, i, weight)
    };
}

static double apply_correction(double *y, const double *delta, int first, int end)
{
    double norm = 0.0;
    for (int i = first; i < end; ++i) {
        y[i] += delta[i];
        double change = isfinite(y[i]) ? fabs(delta[i]) : INFINITY;
        if (change > norm)
            norm = change;
    }
    return norm;
}

static double max_residual(const double *y, int first, int end, double weight)
{
    double norm = 0.0;
    for (int i = first; i < end; ++i) {
        double value = residual(y, i, weight);
        double magnitude = isfinite(value) ? fabs(value) : INFINITY;
        if (magnitude > norm)
            norm = magnitude;
    }
    return norm;
}

static void reduce_row(Row *rows, int i, int stride, int n)
{
    Row left = rows[i - stride];
    double factor = rows[i].left / left.diagonal;
    rows[i].left = -factor * left.left;
    rows[i].diagonal -= factor * left.right;
    rows[i].rhs -= factor * left.rhs;

    if (i + stride < n) {
        Row right = rows[i + stride];
        factor = rows[i].right / right.diagonal;
        rows[i].right = -factor * right.right;
        rows[i].diagonal -= factor * right.left;
        rows[i].rhs -= factor * right.rhs;
    }
}

static void restore_row(const Row *rows, double *delta, int i, int stride, int n)
{
    double rhs = rows[i].rhs - rows[i].left * delta[i - stride];
    if (i + stride < n)
        rhs -= rows[i].right * delta[i + stride];
    delta[i] = rhs / rows[i].diagonal;
}

static void solve_coarse(Row *rows, double *delta, int n, int first_stride)
{
    int stride = first_stride;
    for (; stride <= (n - 1) / 2; stride *= 2) {
        for (int i = 2 * stride; i < n; i += 2 * stride)
            reduce_row(rows, i, stride, n);
    }
    for (; stride >= first_stride; stride /= 2) {
        for (int i = stride; i < n; i += 2 * stride)
            restore_row(rows, delta, i, stride, n);
    }
}

static int solve(double *y, Row *rows, double *delta, double *corrections,
                 int n, double scaled_step)
{
    double step_squared = scaled_step * scaled_step;
    double weight = step_squared / 12.0;
    double norm = 0.0;
    int converged = 0;
    #pragma omp parallel reduction(max:norm)
    {
        int team = omp_get_num_threads();
        int worker = omp_get_thread_num();
        int width = 1;
        while (width <= (n - 1) / (2 * team))
            width *= 2;

        int blocks = (n - 1) / width + 1;
        int first_block = (int)((long long)blocks * worker / team);
        int end_block = (int)((long long)blocks * (worker + 1) / team);
        int start = first_block * width;
        int first = start > 0 ? start : 1;
        int end = end_block * width;
        if (end > n)
            end = n;
        double correction = 0.0;
        int step = 0;

        do {
            for (int i = first; i < end; ++i)
                rows[i] = jacobian_row(y, i, n, weight);

            for (int d = 1; d < width; d *= 2)
                for (int i = start + 2 * d; i < end; i += 2 * d)
                    if (i & (width - 1))
                        reduce_row(rows, i, d, n);

            #pragma omp barrier
            #pragma omp master
            {
                for (int d = 1; d < width; d *= 2)
                    for (int i = width; i < n; i += width)
                        reduce_row(rows, i, d, n);
                solve_coarse(rows, delta, n, width);
            }
            #pragma omp barrier

            for (int d = width / 2; d > 0; d /= 2)
                for (int i = start + d; i < end; i += 2 * d)
                    restore_row(rows, delta, i, d, n);

            double *partial = corrections + (step % 2) * team;
            partial[worker] = apply_correction(y, delta, first, end);
            #pragma omp barrier
            correction = 0.0;
            for (int i = 0; i < team; ++i)
                if (partial[i] > correction)
                    correction = partial[i];

            ++step;
        } while (correction > correction_tolerance && isfinite(correction) &&
                 step < MAX_NEWTON_ITERATIONS);

        norm = max_residual(y, first, end, weight) / step_squared;
        if (worker == 0)
            converged = correction <= correction_tolerance;
    }
    return converged && norm <= residual_tolerance;
}

static long read_integer(const char *text, long min, long max)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    return !errno && end != text && !*end && value >= min && value <= max ? value : -1;
}

static const double boundary = 1.41421356237309504880;
static const double cosine_amplitude = 1.6;
static const double pi = 3.14159265358979323846;

static double travel_time(double amplitude, double angle)
{
    enum { panels = 64 };
    double step = angle / panels;
    double amplitude_squared = amplitude * amplitude;
    double sum = 0.0;
    for (int j = 0; j <= panels; ++j) {
        double c = cos(j * step);
        double speed = sqrt((amplitude_squared * (1.0 + c * c) - 2.0) / 2.0);
        int weight = j == 0 || j == panels ? 1 : (j % 2 ? 4 : 2);
        sum += weight / speed;
    }
    return step * sum / 3.0;
}

static double cosine_frequency(double half_length, double periods)
{
    double low = boundary;
    double high = 2.0;
    for (int i = 0; i < 40; ++i) {
        double amplitude = (low + high) / 2.0;
        double period = 4.0 * travel_time(amplitude, pi / 2.0);
        double last_drop = travel_time(amplitude, acos(boundary / amplitude));
        if (periods * period + last_drop > half_length)
            low = amplitude;
        else
            high = amplitude;
    }
    double period = 4.0 * travel_time((low + high) / 2.0, pi / 2.0);
    return 2.0 * pi * (half_length / 10.0) / period;
}

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "Usage: %s a threads [intervals|0] > profile.csv\n", argv[0]);
        return EXIT_FAILURE;
    }

    char *end;
    double a = strtod(argv[1], &end);
    int threads = (int)read_integer(argv[2], 1, INT_MAX / MAX_ROWS_PER_THREAD);
    int n = argc == 4 ? (int)read_integer(argv[3], 0, INT_MAX / 4) : 0;
    if (end == argv[1] || *end || !(a >= 100.0 && a <= 1e6) || threads < 1 || n < 0) {
        fputs("Expected 100 <= a <= 1000000, threads >= 1 and intervals >= 0.\n", stderr);
        return EXIT_FAILURE;
    }

    double scaled_length = 20.0 * sqrt(a);
    int min_intervals = (int)ceil(scaled_length / max_scaled_step);
    if (n == 0) {
        n = threads * MIN_ROWS_PER_THREAD + 1;
        if (n < min_intervals)
            n = min_intervals;
        n += n % 2;
    }
    if (n < min_intervals || n - 1 < threads * MIN_ROWS_PER_THREAD
                          || n - 1 > threads * MAX_ROWS_PER_THREAD) {
        fprintf(stderr, "Need at least %d intervals and 400..4000 interior nodes per thread.\n",
                min_intervals);
        return EXIT_FAILURE;
    }

    size_t size = (size_t)n + 1;
    double *y = calloc(2 * (size + (size_t)threads), sizeof(*y));
    Row *rows = malloc(size * sizeof(*rows));
    int result = EXIT_FAILURE;
    if (!y || !rows) {
        fputs("Unable to allocate the grid.\n", stderr);
        goto cleanup;
    }
    double *delta = y + size;
    double *corrections = delta + size;
    y[0] = y[n] = boundary;

    const int period_offsets[] = {0, -1, 1};
    double half_length = scaled_length / 2.0;
    double boundary_phase = acos(boundary / cosine_amplitude);
    double periods = round((half_length - boundary_phase) / (2.0 * pi));

    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    int converged = 0;
    for (size_t attempt = 0; attempt < sizeof(period_offsets) / sizeof(*period_offsets); ++attempt) {
        double frequency = cosine_frequency(half_length, periods + period_offsets[attempt]);
        int actual_threads = 0;
        #pragma omp parallel
        {
            #pragma omp master
            {
                actual_threads = omp_get_num_threads();
            }

            #pragma omp for schedule(static)
            for (int i = 1; i < n; ++i) {
                double x = 10.0 * (2.0 * i - n) / n;
                y[i] = cosine_amplitude * cos(frequency * x);
            }
        }
        if (actual_threads != threads) {
            fprintf(stderr, "OpenMP started %d of %d requested threads.\n", actual_threads, threads);
            goto cleanup;
        }
        converged = solve(y, rows, delta, corrections, n, scaled_length / n);
        if (converged)
            break;
    }
    if (!converged) {
        fputs("Newton iteration failed to converge.\n", stderr);
        goto cleanup;
    }

    puts("x,y");
    for (int i = 0; i <= n; ++i)
        printf("%.17g,%.17g\n", 10.0 * (2.0 * i - n) / n, y[i]);
    if (fflush(stdout) != 0 || ferror(stdout)) {
        fputs("Unable to write the solution.\n", stderr);
        goto cleanup;
    }
    result = EXIT_SUCCESS;

cleanup:
    free(rows);
    free(y);
    return result;
}
