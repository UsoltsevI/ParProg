#include <errno.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static void thomas_sweep(Row *rows, double *delta, int n, int stride)
{
    for (int i = 2 * stride; i < n; i += stride) {
        Row previous = rows[i - stride];
        double factor = rows[i].left / previous.diagonal;
        rows[i].diagonal -= factor * previous.right;
        rows[i].rhs -= factor * previous.rhs;
    }

    for (int i = (n - 1) / stride * stride; i > 0; i -= stride) {
        double rhs = rows[i].rhs;
        if (i + stride < n)
            rhs -= rows[i].right * delta[i + stride];
        delta[i] = rhs / rows[i].diagonal;
    }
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

#ifdef B3_NEWTON_TRACE
void trace_newton(const double *y, int n, int iteration, double correction, double norm);
#define TRACE_NEWTON(...) trace_newton(__VA_ARGS__)
#else
#define TRACE_NEWTON(...) ((void)0)
#endif

static int solve(double *y, Row *rows, double *delta, double *corrections,
                 int n, double scaled_step, int thomas, double *residual_norm)
{
    double step_squared = scaled_step * scaled_step;
    double weight = step_squared / 12.0;
    double norm = 0.0;
    int iterations = 0;
    #pragma omp parallel if(!thomas) reduction(max:norm)
    {
        int team = omp_get_num_threads();
        int worker = omp_get_thread_num();
        int width = 1;
        while (!thomas && width <= (n - 1) / (2 * team))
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

        if (thomas)
            TRACE_NEWTON(y, n, 0, NAN, max_residual(y, first, end, weight) / step_squared);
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
                thomas_sweep(rows, delta, n, width);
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
            if (thomas)
                TRACE_NEWTON(y, n, step, correction, max_residual(y, first, end, weight) / step_squared);
        } while (correction > correction_tolerance && isfinite(correction) &&
                 step < MAX_NEWTON_ITERATIONS);

        norm = max_residual(y, first, end, weight) / step_squared;
        if (worker == 0 && correction <= correction_tolerance)
            iterations = step;
    }
    *residual_norm = norm;
    return norm <= residual_tolerance ? iterations : 0;
}

static long read_integer(const char *text, long min, long max)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    return !errno && end != text && !*end && value >= min && value <= max ? value : -1;
}

static int write_profile(const char *path, const double *y, int n)
{
    FILE *file = fopen(path, "w");
    if (!file)
        return -1;
    fputs("x,y\n", file);
    for (int i = 0; i <= n; ++i)
        fprintf(file, "%.17g,%.17g\n", 10.0 * (2.0 * i - n) / n, y[i]);
    int failed = ferror(file);
    return fclose(file) || failed ? -1 : 0;
}

#ifdef B3_EXTERNAL_GUESS
#ifndef B3_GUESS_FUNCTION
#define B3_GUESS_FUNCTION trig_initial_guess
#endif
void B3_GUESS_FUNCTION(double *y, int n, double a);
#else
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
#endif

int main(int argc, char **argv)
{
    const char *program = argv[0];
    const char *omega_option = "";
    char *end;
#ifndef B3_EXTERNAL_GUESS
    double frequency = 0.0;
    omega_option = "[--omega frequency] ";
    if (argc >= 3 && strcmp(argv[1], "--omega") == 0) {
        frequency = strtod(argv[2], &end);
        if (end == argv[2] || *end || !(frequency > 0.0 && isfinite(10.0 * frequency))) {
            fputs("Expected a positive, finite cosine frequency.\n", stderr);
            return EXIT_FAILURE;
        }
        argc -= 2;
        argv += 2;
    }
#endif
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "Usage: %s %sa threads [intervals|0 [profile.csv]]\n"
                        "       %s %s--thomas a [intervals|0 [profile.csv]]\n",
                program, omega_option, program, omega_option);
        return EXIT_FAILURE;
    }

    int use_thomas = strcmp(argv[1], "--thomas") == 0;
    const char *a_text = argv[use_thomas ? 2 : 1];
    double a = strtod(a_text, &end);
    int threads = use_thomas ? 1 : (int)read_integer(argv[2], 1, INT_MAX / MAX_ROWS_PER_THREAD);
    int n = argc >= 4 ? (int)read_integer(argv[3], 0, INT_MAX / 4) : 0;
    if (end == a_text || *end || !(a >= 100.0 && a <= 1e6) || threads < 1 || n < 0) {
        fprintf(stderr, "Expected 100 <= a <= 1000000, threads >= 1 and intervals >= 0.\n");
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
    if (n < min_intervals || (!use_thomas && (n - 1 < threads * MIN_ROWS_PER_THREAD ||
                                             n - 1 > threads * MAX_ROWS_PER_THREAD))) {
        fprintf(stderr, "Need at least %d intervals%s.\n", min_intervals,
                use_thomas ? "" : " and 400..4000 interior nodes per thread");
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

    int attempts = 1;
#ifndef B3_EXTERNAL_GUESS
    const int period_offsets[] = {0, -1, 1};
    double half_length = scaled_length / 2.0;
    double boundary_phase = acos(boundary / cosine_amplitude);
    double nominal_periods = round((half_length - boundary_phase) / (2.0 * pi));
    int automatic_frequency = frequency == 0.0;
    if (automatic_frequency)
        attempts = sizeof(period_offsets) / sizeof(*period_offsets);
#endif
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    int iterations = 0;
    double residual_norm = INFINITY;
    double seconds = 0.0;
    for (int attempt = 0; attempt < attempts && iterations == 0; ++attempt) {
#ifndef B3_EXTERNAL_GUESS
        if (automatic_frequency)
            frequency = cosine_frequency(half_length, nominal_periods + period_offsets[attempt]);
#endif
        int actual_threads = 0;
        #pragma omp parallel if(!use_thomas)
        {
            #pragma omp master
            {
                actual_threads = omp_get_num_threads();
#ifdef B3_EXTERNAL_GUESS
                B3_GUESS_FUNCTION(y, n, a);
#endif
            }
#ifndef B3_EXTERNAL_GUESS
            #pragma omp for schedule(static) nowait
            for (int i = 1; i < n; ++i) {
                double x = 10.0 * (2.0 * i - n) / n;
                y[i] = cosine_amplitude * cos(frequency * x);
            }
#endif
        }
#ifndef B3_EXTERNAL_GUESS
        y[0] = y[n] = boundary;
#endif
        if (actual_threads != threads) {
            fprintf(stderr, "OpenMP started %d of %d requested threads.\n", actual_threads, threads);
            goto cleanup;
        }

#ifdef B3_NEWTON_TRACE
        if (use_thomas)
            fprintf(stderr, "attempt,%d,,\n", attempt + 1);
#endif
        double start = omp_get_wtime();
        iterations = solve(y, rows, delta, corrections, n, scaled_length / n,
                           use_thomas, &residual_norm);
        seconds += omp_get_wtime() - start;
    }
    if (iterations == 0) {
        fprintf(stderr, "Newton iteration failed (scaled residual %.3e).\n", residual_norm);
        goto cleanup;
    }

    double symmetry_error = 0.0;
    for (int i = 0; i <= n; ++i) {
        symmetry_error = fmax(symmetry_error, fabs(y[i] - y[n - i]));
    }
    if (argc == 5 && write_profile(argv[4], y, n) != 0) {
        fprintf(stderr, "Unable to write %s.\n", argv[4]);
        goto cleanup;
    }
    puts("a,threads,intervals,min_rows,max_rows,h,scaled_h,iterations,"
         "residual_inf,symmetry_inf,seconds");
    printf("%.12g,%d,%d,%d,%d,%.12g,%.12g,%d,%.12g,%.12g,%.9g\n",
           a, threads, n, (n - 1) / threads, (n - 1 + threads - 1) / threads,
           20.0 / n, scaled_length / n, iterations, residual_norm, symmetry_error, seconds);
    result = EXIT_SUCCESS;

cleanup:
    free(rows);
    free(y);
    return result;
}
