set terminal pngcairo size 1240,880 enhanced font "DejaVu Sans,15" background rgb "#ffffff"
set output "results/boundary_b3.png"
set encoding utf8
set datafile separator comma
set border lc rgb "#526171"
set grid lc rgb "#e1e9ee"
set style line 1 lc rgb "#007a79" lw 2 pt 7 ps 1.15
set style line 2 lc rgb "#cd5428" lw 2 dt 2
set multiplot layout 2,2 margins 0.105,0.96,0.09,0.93 spacing 0.12,0.15

set title "Решение на всём отрезке, a = 100"
set xlabel "x"
set ylabel "y(x)"
set xrange [-10:10]
set yrange [-1.9:1.9]
set key off
plot "results/profile_100.csv" using 1:2 with lines ls 1

set title "Решение у правой границы"
set xlabel "√a (10 - x)"
set xrange [0:13]
set key top right
plot "results/profile_100.csv" using ((10-$1)*10):2 with lines ls 1 title "a = 100", \
     "results/profile_1000000.csv" using ((10-$1)*1000):2 with lines ls 2 title "a = 10^6"

set title "Сходимость по сетке, a = 100"
set xlabel "Шаг h"
set ylabel "Макс. ошибка"
set logscale xy
set xrange [0.001:0.014]
set yrange [2e-9:8e-5]
set xtics (0.00125,0.0025,0.005,0.01)
set format x "%g"
set format y "%.0e"
set key top left
plot "results/convergence.csv" using 6:11 with linespoints ls 1 title "Численно", \
     2078.528*x**4 with lines ls 2 title "∝ h^4"

unset logscale
set title "Ускорение, a = 400"
set xlabel "Число потоков p"
set ylabel "Время прогонки / время редукции"
set format x "%g"
set format y "%g"
set xtics (1,2,4,8)
set xrange [0.6:8.4]
set yrange [0:*]
set offsets 0, 0, 0.075, 0
set key bottom right
plot "results/scaling.csv" using 1:6 with linespoints ls 2 pt 5 title "N = 4000", \
     "results/scaling_32000.csv" using 1:6 with linespoints ls 1 title "N = 32000", \
     1 with lines lc rgb "#667487" dt 3 title "Прогонка"

unset multiplot
