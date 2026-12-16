#!/usr/bin/env bash
# rq1.sh: fig5's acquire result (acq:notbad2). The 60 data sets =
# every MOOT optimization table under 10,000 rows (62), minus the two
# widest (Scrum1k, home_data_for_ml_course) that fig5 drops. Each
# prints its mean win gain as a rounded percent.
# Timing: ~7 secs wall under pypy3, but that is 8 jobs at once: the
# work is ~45 cpu secs = ~0.75 cpu secs per data set = ~0.75 ms per
# plan (10 folds x 100 rows = 1,000 plans per set; the folds are
# summed, never divided out). Those seconds also cover acquire, the
# referee and 60 interpreter starts, which the paper's planner-only
# times exclude, so treat this as an upper bound on the planner.
Moot=$HOME/gits/moot/optimize
for f in $(find $Moot -name '*.csv'); do
  [ $(wc -l < $f) -lt 10001 ] && echo $f
done |
  grep -v -e Scrum1k -e home_data_for_ml_course | sort |
  xargs -P 8 -I{} pypy3 enuf.py -file {} -planners |
  sort -n |
  awk '{a[NR]=$0} END {q=int((NR+3)/4)
       for(i=1;i<=NR;i++) printf "%3s%s", a[i], (i%q && i<NR) ? " " : "\n"}'
