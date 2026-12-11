CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
OPENMP ?= -fopenmp

.PHONY: all experiments newton_cn clean

all: boundary_b3

boundary_b3: boundary_b3.c Makefile
	sed -e 's/MAX_ROWS_PER_THREAD = 4000/MAX_ROWS_PER_THREAD = 32000/' \
		-e 's/400\.\.4000 interior nodes per thread/400..32000 interior nodes per thread/' $< | \
		$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) $(LDFLAGS) -o $@ -x c - -x none $(LDLIBS) -lm

boundary_b3_trace: boundary_b3.c trace_cn.awk ../newton_trace.c Makefile
	awk -f trace_cn.awk $< | \
		$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP) $(LDFLAGS) -o $@ -x c - -x none ../newton_trace.c $(LDLIBS) -lm

newton_cn: boundary_b3 boundary_b3_trace
	sh run_experiments.sh newton

experiments: boundary_b3 boundary_b3_trace
	sh run_experiments.sh

clean:
	$(RM) boundary_b3 boundary_b3_trace
