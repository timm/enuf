# ENUF(1)

[ [man page](https://timm.github.io/enuf/) |
[browse the source](https://timm.github.io/enuf/enuf.html) |
[github.com/timm/enuf](https://github.com/timm/enuf) ]

## NAME

**enuf** — just enough to regress, classify, optimize, plan, and
explain.

## SYNOPSIS

    python3 -m enuf [-key value ...] [-test ...]
    pypy3 enuf.py   [-key value ...] [-test ...]

## DESCRIPTION

**enuf** is one small Python file, no dependencies, that does
multi-objective optimization, planning, classification and regression
over tabular data, from very few labels (default: 45). Arguments are
processed left to right: `-key value` sets an option; `-name` runs
`test_name`, reseeding first.

The process, in one breath:

1. **acquire**: label a few random rows; then, up to the budget,
   label the pool row nearest the best labels' centroid and furthest
   from the rest's (best/rest active learning).
2. **plan**: sort the labels by distance to heaven; contrast the best
   sqrt(n) against the rest, scoring each (column, bin) by how far
   its rows beat the other group; keep the positive scores as one
   ranked list. A plan moves a row into the list's first k bins.
3. **predict** (when asked): classify and regress with an ensemble of
   random-projection index trees over binned rows, 1nn within each
   leaf.

Everything downstream — distance, bins, trees — sees **y** values
only through the purchased labels.

## INSTALLATION

    pip install enuf

    # the data: MOOT, a repository of multi-objective tables
    # --depth 1 skips 197MB of git history, not the data
    git clone --depth 1 https://github.com/timm/moot ~/gits/moot

Optional, and worth it for anything bigger than a demo: pypy3 runs the
test suite about three times faster (measured on `-all`: 7.8s under
CPython 3.14, 2.3s under PyPy 3.12).

    brew install pypy3          # macOS; or: apt install pypy3
    pypy3 -m pip install enuf   # pypy has its own site-packages

A CPython `pip install` is invisible to pypy3, so install under each
interpreter you mean to use. Needs Python >= 3.10 (the code uses match
statements). enuf's defaults expect MOOT at `~/gits/moot`; one sample
table (auto93.csv) ships in the repo, so the demos run before MOOT is
cloned:
`python3 -m enuf -file auto93.csv -planner`.

## DATA FORMAT

csv, where the header carries the instructions. The column name says
how to treat the column; the code never needs a schema. From
auto93.csv, 398 cars:

    Clndrs,Volume,HpX,Model,origin,Lbs-,Acc+,Mpg+
    8,304,193,70,1,4732,18.5,10
    ...

- **Upper case first letter**: numeric column (Clndrs, Lbs-); else
  symbolic (origin)
- **trailing `-` or `+`**: a goal, to minimize or maximize (Lbs-,
  Acc+, Mpg+)
- **trailing `!`**: the class to predict
- **trailing `X`**: ignore this column (HpX)

So this file has 4 x columns to reason from, 3 y goals to optimize,
and one to skip. Cells holding `?` are missing values. A row's
**distance to heaven** (d2h) is its y columns' normalized distance to
the ideal (1 for each +, 0 for each -); smaller is better, and
**win** rescales it so 0 = an average row, 100 = the best row.

## OPTIONS

Four families: what to label (`-start -budget -pool`), how to check
(`-check -testRatio`), how to learn (`-bins -cuts -voters -cap
-rcap`), how to measure distance (`-p`). Defaults are the paper's
settings; most results need no tuning.

| flag | meaning | default |
|------|---------|---------|
| -file F | csv table to load | ~/gits/moot/optimize/misc/auto93.csv |
| -seed I | random number seed | 1234567891 |
| -budget I | labels bought per run | 45 |
| -start I | initial random labels | 4 |
| -pool I | candidate rows the acquirer scores | 256 |
| -check I | top test rows checked by validate | 5 |
| -testRatio R | holdout fraction | .5 |
| -bins I | bins per numeric column, planning | 5 |
| -cuts I | quantile cuts per column, learning | 16 |
| -voters I | trees in the nn ensemble | 30 |
| -p I | Minkowski distance exponent | 2 |
| -cap I | training rows per class, classify | 200 |
| -rcap I | training rows, regress | 1000 |

## TEST SUITE

The tests are the documentation of record: each `test_x` in enuf.py
is a worked example, run from the command line as `-x`. Each reseeds
first, so runs are reproducible; several also assert, so `-all`
doubles as a regression suite (7.8s on CPython, 2.3s on pypy3).

| command | what it shows |
|---------|---------------|
| -the | print the current options |
| -tbl | load a table; shape and middle row; assert Num/Sym summaries |
| -dist | distance sanity checks (identity, 0..1 range); nearest/farthest neighbours |
| -classify | ensemble vs 1nn accuracy on iris, diabetes, soybean |
| -regress | ensemble vs 1nn error on three regressions; asserts beating the mean |
| -acquire | active learning vs random labelling at the same budget |
| -planner | one table's top plan rules, and their win gain on held-out rows |
| -planners | 5x2 cross-val of acquire + planner; mean win gain as a rounded percent (rq1.sh maps this over 60 tables) |
| -all | run every test, reseeding before each |

## EXAMPLES

    # what settings am I running?
    python3 -m enuf -the

    # plan rules for a car design table
    pypy3 enuf.py -file auto93.csv -planner

    # smaller label budget, different seed
    pypy3 enuf.py -budget 20 -seed 42 -acquire

    # the acquire result, over the 60 study data sets
    bash rq1.sh

## FILES

- `enuf.py` — the program; also the documentation of record
- `rq1.sh` — reruns the paper's fig5 acquire result
- `auto93.csv` — sample table: 398 cars, 3 goals
- `docs/enuf.html` — annotated, colored source listing
- `docs/index.html` — this page, as a man page

## SEE ALSO

MOOT data: [github.com/timm/moot](https://github.com/timm/moot).
Dev repo: [github.com/timm/enuf-dev](https://github.com/timm/enuf-dev).

## AUTHOR

Tim Menzies <timm@ieee.org>. (c) 2027, MIT license.
