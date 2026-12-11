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
    MAX_NEWTON_ITERATIONS = 20,
    FOURIER_TERMS = 16
};

static const double pi = 3.14159265358979323846;
static const double boundary = 1.41421356237309504880;
static const double max_scaled_step = 0.1;
static const double correction_tolerance = 1e-9;
static const double residual_tolerance = 1e-9;

typedef struct {
    double left, diagonal, right, rhs;
} Row;

typedef struct {
    double frequency;
    double coefficients[FOURIER_TERMS];
} Wave;

static double elliptic_k(double modulus)
{
    double mean = 1.0;
    double geometric = sqrt((1.0 - modulus) * (1.0 + modulus));
    while (mean - geometric > 1e-15) {
        double next = 0.5 * (mean + geometric);
        geometric = sqrt(mean * geometric);
        mean = next;
    }
    return pi / (2.0 * mean);
}

static Wave make_wave(double amplitude)
{
    double omega = sqrt(amplitude * amplitude - 1.0);
    double modulus = amplitude / (boundary * omega);
    double k = elliptic_k(modulus);
    double q = exp(-pi * elliptic_k(sqrt(1.0 - modulus * modulus)) / k);
    double weight = sqrt(q);
    Wave wave = {.frequency = pi * omega / (2.0 * k)};
    for (int j = 0; j < FOURIER_TERMS; ++j) {
        wave.coefficients[j] =
            2.0 * pi * amplitude / (modulus * k) * weight / (1.0 + weight * weight);
        weight *= q;
    }
    return wave;
}

static double wave_value(const Wave *wave, double phase)
{
    double current = cos(phase);
    double previous = current;
    double factor = 4.0 * current * current - 2.0;
    double value = 0.0;
    for (int j = 0; j < FOURIER_TERMS; ++j) {
        value += wave->coefficients[j] * current;
        double next = factor * current - previous;
        previous = current;
        current = next;
    }
    return value;
}

static double boundary_phase(const Wave *wave)
{
    double low = 0.0;
    double high = pi / 2.0;
    for (int i = 0; i < 50; ++i) {
        double mid = 0.5 * (low + high);
        if (wave_value(wave, mid) > boundary)
            low = mid;
        else
            high = mid;
    }
    return 0.5 * (low + high);
}

static Wave select_wave(double half_length, int *periods)
{
    Wave wave = make_wave(1.7);
    *periods = (int)lround((wave.frequency * half_length - boundary_phase(&wave))
                          / (2.0 * pi));
    double target = 2.0 * pi * *periods;
    double low = 1.5;
    double high = 2.0;
    for (int i = 0; i < 50; ++i) {
        double mid = 0.5 * (low + high);
        wave = make_wave(mid);
        if (wave.frequency * half_length - boundary_phase(&wave) < target)
            low = mid;
        else
            high = mid;
    }
    return make_wave(0.5 * (low + high));
}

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

static double apply_correction(double *y, const double *delta, int i)
{
    y[i] += delta[i];
    return isfinite(y[i]) ? fabs(delta[i]) : INFINITY;
}

static double scaled_residual(const double *y, int i, double weight, double step_squared)
{
    double value = residual(y, i, weight) / step_squared;
    return isfinite(value) ? fabs(value) : INFINITY;
}

static void thomas_sweep(Row *rows, double *delta, int n)
{
    for (int i = 2; i < n; ++i) {
        double factor = rows[i].left / rows[i - 1].diagonal;
        rows[i].diagonal -= factor * rows[i - 1].right;
        rows[i].rhs -= factor * rows[i - 1].rhs;
    }

    for (int i = n - 1; i > 0; --i) {
        delta[i] = (rows[i].rhs - rows[i].right * delta[i + 1]) / rows[i].diagonal;
    }
}

static int solve_thomas(double *y, Row *rows, double *delta, int n,
                        double scaled_step, double *residual_norm)
{
    double step_squared = scaled_step * scaled_step;
    double weight = step_squared / 12.0;
    double correction_norm;
    int iteration = 0;
    do {
        for (int i = 1; i < n; ++i) {
            rows[i] = jacobian_row(y, i, n, weight);
        }
        thomas_sweep(rows, delta, n);

        correction_norm = 0.0;
        for (int i = 1; i < n; ++i) {
            correction_norm = fmax(correction_norm, apply_correction(y, delta, i));
        }
        ++iteration;
    } while (isfinite(correction_norm) && correction_norm > correction_tolerance
             && iteration < MAX_NEWTON_ITERATIONS);

    double norm = 0.0;
    for (int i = 1; i < n; ++i) {
        norm = fmax(norm, scaled_residual(y, i, weight, step_squared));
    }
    *residual_norm = norm;
    return correction_norm <= correction_tolerance && norm <= residual_tolerance ? iteration : 0;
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

static int solve_reduction(double *y, Row *rows, double *delta, int n,
                           double scaled_step, double *residual_norm)
{
    double step_squared = scaled_step * scaled_step;
    double weight = step_squared / 12.0;
    int threads = 0;
    int coarse_stride = 1;
    int iteration = 0;
    int finished = 0;
    double correction_norm = 0.0;
    #pragma omp parallel
    {
        #pragma omp single
        {
            threads = omp_get_num_threads();
            while ((n - 1) / (2 * coarse_stride) >= 16 * threads)
                coarse_stride *= 2;
        }
        do {
            #pragma omp for schedule(static)
            for (int i = 1; i < n; ++i) {
                rows[i] = jacobian_row(y, i, n, weight);
            }

            for (int stride = 1; stride < coarse_stride; stride *= 2) {
                #pragma omp for schedule(static)
                for (int i = 2 * stride; i < n; i += 2 * stride)
                    reduce_row(rows, i, stride, n);
            }
            #pragma omp single
            {
                solve_coarse(rows, delta, n, coarse_stride);
            }
            for (int stride = coarse_stride / 2; stride >= 1; stride /= 2) {
                #pragma omp for schedule(static)
                for (int i = stride; i < n; i += 2 * stride)
                    restore_row(rows, delta, i, stride, n);
            }
            #pragma omp for schedule(static) reduction(max:correction_norm)
            for (int i = 1; i < n; ++i) {
                correction_norm = fmax(correction_norm, apply_correction(y, delta, i));
            }
            #pragma omp single
            {
                ++iteration;
                finished = !isfinite(correction_norm) || correction_norm <= correction_tolerance
                           || iteration == MAX_NEWTON_ITERATIONS;
                if (!finished)
                    correction_norm = 0.0;
            }
        } while (!finished);
    }

    double norm = 0.0;
    #pragma omp parallel for schedule(static) reduction(max:norm)
    for (int i = 1; i < n; ++i) {
        norm = fmax(norm, scaled_residual(y, i, weight, step_squared));
    }
    *residual_norm = norm;
    return correction_norm <= correction_tolerance && norm <= residual_tolerance ? iteration : 0;
}

static long read_integer(const char *text, long min, long max)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    return !errno && end != text && !*end && value >= min && value <= max ? value : -1;
}

static int write_profile(const char *path, const double *y, const double *reference, int n)
{
    FILE *file = fopen(path, "w");
    if (!file)
        return -1;
    fputs("x,y,y_reference\n", file);
    for (int i = 0; i <= n; ++i)
        fprintf(file, "%.17g,%.17g,%.17g\n", 10.0 * (2.0 * i - n) / n, y[i], reference[i]);
    int failed = ferror(file);
    return fclose(file) || failed ? -1 : 0;
}

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "Usage: %s a threads [intervals|0 [profile.csv]]\n"
                        "       %s --thomas a [intervals|0 [profile.csv]]\n", argv[0], argv[0]);
        return EXIT_FAILURE;
    }

    int use_thomas = strcmp(argv[1], "--thomas") == 0;
    const char *a_text = argv[use_thomas ? 2 : 1];
    char *end;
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
    if (n < min_intervals) {
        fprintf(stderr, "Need at least %d intervals.\n", min_intervals);
        return EXIT_FAILURE;
    }
    if (!use_thomas && (n - 1 < threads * MIN_ROWS_PER_THREAD
                        || n - 1 > threads * MAX_ROWS_PER_THREAD)) {
        fprintf(stderr, "Need at least %d intervals and 400..4000 interior nodes per thread.\n",
                min_intervals);
        return EXIT_FAILURE;
    }

    if (!use_thomas) {
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
        int actual_threads = 0;
        #pragma omp parallel
        {
            #pragma omp single
            {
                actual_threads = omp_get_num_threads();
            }
        }
        if (actual_threads != threads) {
            fprintf(stderr, "OpenMP started %d of %d requested threads.\n", actual_threads, threads);
            return EXIT_FAILURE;
        }
    }

    size_t size = (size_t)n + 1;
    double *y = malloc(size * sizeof(*y));
    double *reference = malloc(size * sizeof(*reference));
    Row *rows = malloc(size * sizeof(*rows));
    double *delta = calloc(size, sizeof(*delta));
    int result = EXIT_FAILURE;
    if (!y || !reference || !rows || !delta) {
        fputs("Unable to allocate the grid.\n", stderr);
        goto cleanup;
    }

    int periods;
    Wave wave = select_wave(scaled_length / 2.0, &periods);
    #pragma omp parallel for schedule(static) if(!use_thomas)
    for (int i = 0; i <= n; ++i) {
        double phase = wave.frequency * (scaled_length / 2.0) * (2.0 * i - n) / n;
        reference[i] = wave_value(&wave, phase);
        y[i] = i == 0 || i == n ? boundary : reference[i];
    }

    double residual_norm;
    double start = omp_get_wtime();
    int iterations = use_thomas
        ? solve_thomas(y, rows, delta, n, scaled_length / n, &residual_norm)
        : solve_reduction(y, rows, delta, n, scaled_length / n, &residual_norm);
    double seconds = omp_get_wtime() - start;
    if (iterations == 0) {
        fprintf(stderr, "Newton iteration failed (scaled residual %.3e).\n", residual_norm);
        goto cleanup;
    }

    double error = 0.0;
    double symmetry_error = 0.0;
    for (int i = 0; i <= n; ++i) {
        error = fmax(error, fabs(y[i] - reference[i]));
        symmetry_error = fmax(symmetry_error, fabs(y[i] - y[n - i]));
    }
    if (argc == 5 && write_profile(argv[4], y, reference, n) != 0) {
        fprintf(stderr, "Unable to write %s.\n", argv[4]);
        goto cleanup;
    }
    puts("a,threads,intervals,min_rows,max_rows,h,scaled_h,periods_per_half,iterations,"
         "residual_inf,error_inf,symmetry_inf,seconds");
    printf("%.12g,%d,%d,%d,%d,%.12g,%.12g,%d,%d,%.12g,%.12g,%.12g,%.9g\n",
           a, threads, n, (n - 1) / threads, (n - 1 + threads - 1) / threads,
           20.0 / n, scaled_length / n, periods, iterations,
           residual_norm, error, symmetry_error, seconds);
    result = EXIT_SUCCESS;

cleanup:
    free(delta);
    free(rows);
    free(reference);
    free(y);
    return result;
}
