set terminal pngcairo size 1280,920 enhanced font "DejaVu Sans,15" background rgb "#ffffff"
set output "results/cos_results.png"
set encoding utf8
set datafile separator comma
set datafile columnheaders
set border lc rgb "#526171"
set grid lc rgb "#e1e9ee"
set style line 1 lc rgb "#007a79" lw 2 pt 7 ps 1.05
set style line 2 lc rgb "#cd5428" lw 2 dt 2
set style line 3 lc rgb "#54667d" lw 2 dt 3

stats "results/cos_iterations.csv" using 1 nooutput
last = int(STATS_max)
stats "results/cos_convergence.csv" using ($1 == 2000 ? $5/$2**4 : 1/0) nooutput
error_scale = STATS_min

set multiplot layout 2,2 margins 0.105,0.96,0.085,0.94 spacing 0.12,0.15

set title "Решение на всём отрезке, a = 100"
set xlabel "x"
set ylabel "y(x)"
set xrange [-10:10]
set yrange [-1.9:1.9]
set xtics 5
set key off
plot "results/cos_profile_100.csv" using 1:2 with lines ls 1

set title "Решение у правой границы"
set xlabel "√a (10 - x)"
set xrange [0:13]
set xtics autofreq
set key top right vertical font ",13"
plot "results/cos_boundary_profiles.csv" using ($1 == 100 ? $2 : 1/0):3 with lines ls 1 title "a = 100", \
     "" using ($1 == 1000000 ? $2 : 1/0):3 with lines ls 2 title "a = 10^6"

set title "Сходимость по сетке, a = 100"
set xlabel "Шаг h"
set ylabel "Макс. ошибка"
set logscale xy
set xrange [0.001:0.014]
set yrange [2e-9:8e-5]
set xtics (0.00125,0.0025,0.005,0.01)
set format x "%g"
set format y "%.0e"
set key top left vertical font ",13"
plot "results/cos_convergence.csv" using 2:5 with linespoints ls 1 title "Численно", \
     error_scale*x**4 with lines ls 2 title "∝ h^4"

unset logscale
set format y "%g"
set xlabel "Число потоков p"
set xtics (1,2,4,8)
set xrange [0.6:8.4]
set yrange [0:*]
set title "Ускорение, a = 100, N = 4000"
set ylabel "Время прогонки / время редукции"
set offsets 0,0,0.08,0
set key bottom right
plot "results/cos_scaling.csv" using 1:4 with linespoints ls 1 title "Циклическая редукция", \
     1 with lines ls 3 title "Прогонка (уровень 1)"
unset multiplot

set terminal pngcairo size 1370,580 enhanced font "DejaVu Sans,15" background rgb "#ffffff"
set output "results/cos_newton.png"
set multiplot layout 1,2 margins 0.08,0.97,0.15,0.88 spacing 0.12,0.05

set title "Профиль вблизи центра на каждом шаге Ньютона"
set xlabel "x"
set ylabel "y^{(k)}(x)"
set xrange [-0.6:0.6]
set xtics 0.2
set yrange [*:*]
set offsets 0,0,0.7,0.05
set key top center horizontal maxrows 2 font ",11"
plot "results/cos_profiles.csv" using ($1 == 0 ? $2 : 1/0):3 with lines ls 2 title "k = 0", \
     for [k=1:last-1] "" using ($1 == k ? $2 : 1/0):3 with lines lw 1.2 title sprintf("k = %d", k), \
     "" using ($1 == last ? $2 : 1/0):3 with lines ls 1 title sprintf("k = %d", last)

set title "Поправка, невязка и ошибка по шагам"
set xlabel "Итерация k (0 — начальное приближение)"
set ylabel "Максимум по узлам"
set logscale y
set format y "%.0e"
set xrange [-0.2:last+0.2]
set yrange [*:*]
set offsets 0,0,0,0
set xtics 1
set key bottom left vertical maxrows 3 font ",12"
plot "results/cos_iterations.csv" using 1:2 with linespoints ls 1 title "Поправка", \
     "" using 1:3 with linespoints ls 2 pt 5 title "Нормированная невязка", \
     "" using 1:4 with linespoints ls 3 pt 9 title "Ошибка относительно cn"
unset multiplot
