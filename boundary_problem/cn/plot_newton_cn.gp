set terminal pngcairo size 1370,580 enhanced font "DejaVu Sans,15" background rgb "#ffffff"
set output "results/cn_newton.png"
set encoding utf8
set datafile separator comma
set datafile columnheaders
set border lc rgb "#526171"
set grid lc rgb "#e1e9ee"
set style line 1 lc rgb "#007a79" lw 2 pt 7 ps 1.05
set style line 2 lc rgb "#cd5428" lw 2 dt 2 pt 5

stats "results/cn_newton_iterations.csv" using 1 nooutput
last = int(STATS_max)
set multiplot layout 1,2 margins 0.08,0.97,0.15,0.88 spacing 0.12,0.05

set title "Профиль на шагах Ньютона, a = 100"
set xlabel "x"
set ylabel "y^{(k)}(x)"
set xrange [-0.6:0.6]
set xtics 0.2
set yrange [-1.9:2.3]
set key top center horizontal font ",11"
plot for [k=1:last-1] "results/cn_newton_profiles.csv" \
     using ($1 == k ? $2 : 1/0):3 with lines lw 1.2 title sprintf("k = %d", k), \
     "" using ($1 == last ? $2 : 1/0):3 with lines ls 1 title sprintf("k = %d", last), \
     "" using ($1 == 0 ? $2 : 1/0):3 with lines ls 2 title "k = 0 (старт)"

set title "Поправка и невязка"
set xlabel "Итерация k (0 — начальное приближение)"
set ylabel "Максимум по узлам"
set logscale y
set format y "%.0e"
set xrange [-0.2:last+0.2]
set yrange [*:*]
set xtics 1
set key top right font ",12"
plot "results/cn_newton_iterations.csv" using 1:2 with linespoints ls 1 title "Поправка", \
     "" using 1:3 with linespoints ls 2 title "Нормированная невязка"
unset multiplot
