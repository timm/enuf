# enuf(1)

**enuf** — just enough to regress, classify, optimize, plan, and explain.

One small Python file. No dependencies. Runs fastest under pypy3.

## SYNOPSIS

    python3 -m enuf [-key value ...] [-test ...]

## INSTALL

    pip install enuf
    git clone https://github.com/timm/moot ~/gits/moot   # the data

## PROCESS

Label a few rows (best/rest active learning), sort labels by distance
to heaven, contrast best vs rest bins into one ranked list; a plan
moves a row into the list's first k bins. Also: nn-ensemble classify
and regress. Everything sees y only through the purchased labels.

## DATA

csv; the header carries the instructions: `Upper` first letter =
numeric; trailing `-`/`+` = goal to minimize/maximize; `!` = class;
`X` = ignore; `?` = missing value.

    Clndrs,Volume,HpX,Model,origin,Lbs-,Acc+,Mpg+
    8,304,193,70,1,4732,18.5,10

## EXAMPLE

    python3 -m enuf -file ~/gits/moot/optimize/misc/auto93.csv -planner

Every `test_x` in enuf.py runs as `-x`; `-all` is the regression
suite.

See [README.html](https://timm.github.io/enuf/) for the full man page,
and [docs/index.html](https://timm.github.io/enuf/index.html) for an
annotated source listing.

(c) 2027 Tim Menzies, MIT license.
