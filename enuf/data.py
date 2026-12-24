#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# data : the simplest data model: Num, Sym, and tables of them
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
import math
from types import SimpleNamespace as o
from .lib import cli, csv, EG
BIG = 1E32

# -- Columns --------------------------------------------------------------
Sym = dict                  # symbol -> how often it was seen
Num = lambda: (0, 0, 0)     # n, mu, m2: enough for a mean and an sd

def welford(num,v):
  "Num, updated with one more value v (Welford's running mean, sd)."
  n,mu,m2=num
  n += 1; d = v - mu; mu += d / n
  return n, mu, m2 + d * (v - mu)

def sd(num):
  "Standard deviation of a Num."
  n, _, m2 = num
  return 0 if n < 2 else (m2 / (n - 1)) ** .5

# -- Tables ---------------------------------------------------------------
def add(i, v):
  "Update a Sym, a Num or a Tbl with v; skips '?'. Returns the update."
  if v == "?": return i
  match i:
    case dict()      : i[v] = i.get(v, 0) + 1
    case (n, mu, m2) : return welford(i, v)
    case o(rows=_)   :
      i.rows += [v]
      i.cols.all = [add(c, x) for c, x in zip(i.cols.all, v)]
  return i

def adds(xs, i=None):
  "Add many xs to i (a new Num, if no i)."
  i = Num() if i is None else i
  for x in xs: i = add(i, x)
  return i

def mean(xs):
  "Mean of some numbers."
  return adds(xs)[1]

def Tbl(src):
  "Rows + cols. Names: Upper = Num; ends + or - = goal, ! class, X skip."
  src = iter(src); names = next(src)
  i = o(rows=[], cols=o(names=names, all=[], x=[], y={}, klass=None))
  for at, s in enumerate(names):
    i.cols.all += [Num() if s[0].isupper() else Sym()]
    if s[-1] not in "+-!X": i.cols.x += [at]
    if s[-1] in "+-": i.cols.y[at] = s[-1] != "-" 
    if s[-1] == "!": i.cols.klass = at
  for row in src: add(i, row)
  return i

def clone(tbl, rows=[]):
  "A new table with tbl's columns, holding rows."
  return Tbl([tbl.cols.names] + rows)

# -- Bins -----------------------------------------------------------------
def discretize(lst, bins=5):
  "(lo, hi) for up to `bins` equal-frequency bins, -BIG to BIG; skips '?'."
  lst = sorted(v for v in lst if v != "?")
  cuts = sorted(set(lst[::max(1, len(lst) // bins)][:bins]))[1:]
  return list(zip([-BIG] + cuts, cuts + [BIG]))

def xbins(tbl, bins=5):
  "Yield (at, lo, hi) for every bin of every x column."
  for at in tbl.cols.x:
    col = tbl.cols.all[at]
    if type(col) is Sym:
      for x in col: 
        yield at,x,x
    else:
      for lo,hi in discretize((r[at] for r in tbl.rows), bins):
        yield at,lo,hi

def within(x, lo, hi):
  "True if x is the symbol lo, or lo <= x < hi. Unknowns are never in."
  if x == "?": return False
  return x == lo if lo == hi else lo <= x < hi

# -- Distance -------------------------------------------------------------
def norm(num, v):
  "Squash v to 0..1: the logistic of its z-score."
  if v == "?": return v
  z = (v - num[1]) / (sd(num) + 1e-32)
  return 1 / (1 + math.exp(-1.7 * max(-3, min(3, z))))

def minkowski(xs, p=2):
  "Combine some gaps into one distance, 0..1 (p=2: Euclidean)."
  n, d = 0, 0
  for x in xs: n += 1; d += x ** p
  return (d / n) ** (1 / p)

def disty(tbl, row, p=2):
  "Distance of row's y values to the ideal (0 if minimize, 1 if maximize)."
  return minkowski((abs(norm(tbl.cols.all[at], row[at]) - goal)
                    for at, goal in tbl.cols.y.items()), p)

def win(tbl):
  "A function: row -> 100 if as good as tbl's best row, 0 if average."
  ds = [disty(tbl, r) for r in tbl.rows]
  lo, mu = min(ds), mean(ds)
  return lambda row: 100 * (mu - disty(tbl, row)) / (mu - lo + 1e-32)

# -- Validate -------------------------------------------------------------
def validate(tbl, train, test, maker, score, label=45, check=5):
  "Model from a few train labels; the best of the test rows it ranks top."
  lab = clone(tbl, train[:label])           # all we know about y, so far
  model = maker(lab)
  top = sorted(test, key=lambda r: score(model, r))[:check]  # x only
  lab = clone(tbl, lab.rows + top)          # label those few as well
  return model, min(top, key=lambda r: disty(lab, r))

# -- Tests ----------------------------------------------------------------
def test_num():
  "A Num's mean and sd match the textbook answer."
  num = adds([2, 4, 4, 4, 5, 5, 7, 9])
  assert num[0] == 8 and round(num[1], 3) == 5
  assert round(sd(num), 3) == 2.138

def test_sym():
  "A Sym counts its symbols; '?' is skipped."
  assert adds("aaab?", Sym()) == {"a": 3, "b": 1}

def test_tbl():
  "Column names say which columns are x, which are y goals."
  tbl = Tbl(csv(EG)); names = tbl.cols.names
  print("  x", *[names[at] for at in tbl.cols.x])
  print("  y", *[names[at] for at in tbl.cols.y])
  assert len(tbl.rows) == 398 and len(tbl.cols.x) == 4
  assert tbl.cols.y == {5: False, 6: True, 7: True}

def test_cuts():
  "Bins run from -BIG to BIG; each starts where the last one ended."
  bins = discretize(list(range(100)) + ["?"], 4)
  print(" ", bins)
  assert len(bins) == 4 and bins[0][0] == -BIG and bins[-1][1] == BIG
  assert all(a[1] == b[0] for a, b in zip(bins, bins[1:]))

def test_disty():
  "Sort rows by distance to the ideal; print the two best and worst."
  tbl = Tbl(csv(EG))
  rows = sorted(tbl.rows, key=lambda r: disty(tbl, r))
  for row in rows[:2] + rows[-2:]: print(f"  {disty(tbl, row):.2f}", row)
  assert 0 <= disty(tbl, rows[0]) < disty(tbl, rows[-1]) <= 1

def test_win():
  "The best row wins 100; the average win is 0."
  tbl = Tbl(csv(EG))
  wins = sorted(map(win(tbl), tbl.rows))
  print("  wins", *[round(w) for w in wins[::50]])
  assert round(wins[-1]) == 100 and round(mean(wins)) == 0

if __name__ == "__main__": cli(o(), globals())
