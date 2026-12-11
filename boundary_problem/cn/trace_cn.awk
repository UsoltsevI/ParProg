# Instrument only the sequential Newton loop in the diagnostic build.
/^static int solve_thomas\(/ {
    print "void trace_newton(const double *, int, int, double, double);"
    print "static void trace_thomas(const double *y, int n, int iteration,"
    print "                         double correction, double weight, double step_squared)"
    print "{"
    print "    double norm = 0.0;"
    print "    for (int i = 1; i < n; ++i)"
    print "        norm = fmax(norm, scaled_residual(y, i, weight, step_squared));"
    print "    trace_newton(y, n, iteration, correction, norm);"
    print "}"
    print ""
    in_thomas = 1
}

{ print }

in_thomas && $0 == "    int iteration = 0;" {
    print "    trace_thomas(y, n, iteration, NAN, weight, step_squared);"
    ++initial
}

in_thomas && $0 == "        ++iteration;" {
    print "        trace_thomas(y, n, iteration, correction_norm, weight, step_squared);"
    ++steps
}

in_thomas && /^}/ { in_thomas = 0 }

END {
    if (initial != 1 || steps != 1)
        print "#error Could not instrument both Newton trace points"
}
