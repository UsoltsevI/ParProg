#include <stdlib.h>
#include <time.h>

#include "reference.h"

int main(void)
{
    double (*a)[JSIZE] = malloc((size_t)ISIZE * sizeof(*a));
    if (a == NULL) {
        perror("malloc");
        return EXIT_FAILURE;
    }
    init_rows(a, 0, ISIZE);

    struct timespec begin, end;
    clock_gettime(CLOCK_MONOTONIC, &begin);
    transform_rows(a, ISIZE);
    clock_gettime(CLOCK_MONOTONIC, &end);

    double elapsed = (end.tv_sec - begin.tv_sec)
                   + (end.tv_nsec - begin.tv_nsec) * 1e-9;
    printf("reference time = %.6f s\n", elapsed);

    int failed = write_result(a);
    free(a);
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
