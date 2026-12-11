CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
OPENMP ?= -fopenmp

.PHONY: all experiments clean

all: boundary_b3

boundary_b3: boundary_b3.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) $(LDFLAGS) -o $@ $< $(LDLIBS) -lm

experiments: boundary_b3
	sh run_experiments.sh

clean:
	$(RM) boundary_b3
