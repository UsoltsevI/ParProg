CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
OPENMP ?= -fopenmp

SOLVER = ../cos/boundary_b3_cos.c

.PHONY: all clean

all: boundary_b3_trig boundary_b3_one_cosine boundary_b3_constant boundary_b3_constant_boundary

boundary_b3_trig: $(SOLVER) boundary_b3_trig.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) -DB3_EXTERNAL_GUESS $(LDFLAGS) -o $@ $^ $(LDLIBS) -lm

boundary_b3_one_cosine: $(SOLVER) boundary_b3_trig.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) -DB3_EXTERNAL_GUESS -DB3_ONE_COSINE $(LDFLAGS) -o $@ $^ $(LDLIBS) -lm

boundary_b3_constant: $(SOLVER) boundary_b3_constant.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) -DB3_EXTERNAL_GUESS -DB3_GUESS_FUNCTION=constant_initial_guess \
		$(LDFLAGS) -o $@ $^ $(LDLIBS) -lm

boundary_b3_constant_boundary: $(SOLVER) boundary_b3_constant.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) -DB3_EXTERNAL_GUESS -DB3_GUESS_FUNCTION=constant_initial_guess \
		-DB3_CONSTANT_AT_BOUNDARY $(LDFLAGS) -o $@ $^ $(LDLIBS) -lm

clean:
	$(RM) boundary_b3_trig boundary_b3_one_cosine boundary_b3_constant boundary_b3_constant_boundary
