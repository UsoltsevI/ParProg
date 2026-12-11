CN_TARGETS = boundary_b3 boundary_b3_trace newton_cn experiments
COS_TARGETS = boundary_b3_cos boundary_b3_cos_trace boundary_b3_cosine_100 boundary_b3_cosine_100_trace experiments_cos
EXPERIMENT_TARGETS = boundary_b3_trig boundary_b3_one_cosine boundary_b3_constant boundary_b3_constant_boundary

.PHONY: all clean $(CN_TARGETS) $(COS_TARGETS) $(EXPERIMENT_TARGETS)

all: boundary_b3_cos

$(CN_TARGETS):
	$(MAKE) -C cn $@

$(COS_TARGETS):
	$(MAKE) -C cos $@

$(EXPERIMENT_TARGETS):
	$(MAKE) -C experiments $@

clean:
	$(MAKE) -C cn clean
	$(MAKE) -C cos clean
	$(MAKE) -C experiments clean
