CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
OPENMP ?= -fopenmp

.PHONY: all experiments experiments_cos clean

all: boundary_b3_cos

boundary_b3_cos boundary_b3_cosine_100: boundary_b3_cos.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) $(LDFLAGS) -o $@ $< $(LDLIBS) -lm

boundary_b3_cos_simple: boundary_b3_cos_simple.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) $(LDFLAGS) -o $@ $< $(LDLIBS) -lm

boundary_b3_cos_trace boundary_b3_cosine_100_trace: boundary_b3_cos.c ../newton_trace.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) -DB3_NEWTON_TRACE $(LDFLAGS) -o $@ $^ $(LDLIBS) -lm

experiments experiments_cos: boundary_b3_cos boundary_b3_cos_trace
	$(MAKE) -C ../cn boundary_b3
	python3 run_cos_experiments.py

clean:
	$(RM) boundary_b3_cos boundary_b3_cos_simple boundary_b3_cos_trace boundary_b3_cosine_100 boundary_b3_cosine_100_trace
