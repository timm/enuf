#!/usr/bin/env python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=69 :
"""
enuf_eg.py : demos and tests for enuf; statistics to judge learners
(c)2027 Tim Menzies, <timm@ieee.org> MIT License

USAGE: ./enuf_eg.py [OPTIONS] [COMMANDS]    (read left to right)

OPTIONS (as well as those of enuf.py):
  --cliff   small effect, Cliff's delta          = 0.195
  --conf    95% confidence, Kolmogorov-Smirnov   = 1.36
  --reg     data for regression = ~/gits/moot/regression/housing.csv
  --cls     data for classes = ~/gits/moot/classify/diabetes.csv

COMMANDS:
  --all       run all of the following"""

import random
from bisect import bisect_left, bisect_right
import enuf
from enuf import *

vars(the).update(settings(__doc__))

# -- statistics -----------------------------------------------------
def mean(xs): xs = list(xs); return sum(xs) / len(xs)

def median(xs): xs = sorted(xs); return xs[len(xs) // 2]

def below(xs, v):              # count of sorted xs < v, plus <= v
  return bisect_left(xs, v) + bisect_right(xs, v)

def cliffs(xs, ys):            # 0..1: how one-sided are the pairs?
  return abs(sum(below(ys, x) - len(ys) for x in xs)
             ) / len(xs) / len(ys)

def ks(xs, ys):                # biggest gap between the two cdfs
  n, m = len(xs), len(ys)
  return max(abs(bisect_right(xs, v)/n - bisect_right(ys, v)/m)
             for v in xs + ys) / ((n + m) / (n * m)) ** .5

def same(xs, ys):              # small, or insignificant, difference?
  xs, ys = sorted(xs), sorted(ys)
  return cliffs(xs, ys) <= the.cliff or ks(xs, ys) <= the.conf

def rank(d):                   # {name: nums} -> {name: rank}
  out, pool, r = {}, [], 1     # 1 = lowest median; `same` lists tie
  for k in sorted(d, key=lambda k: (median(d[k]), k)):
    if pool and not same(pool, d[k]): r, pool = r + 1, []
    pool += d[k]; out[k] = r
  return out

def auc(xs):                   # xs = [(score, wanted?)]
  yes = [s for s,want in xs if want]
  no  = sorted(s for s,want in xs if not want)
  return sum(below(no, s) for s in yes) / (2*len(yes)*len(no) + 1e-32)

def xval(rows, repeats=5):     # (train,test), swapped, 5 times
  for seed in range(repeats):
    random.seed(seed); rows = rows[:]; random.shuffle(rows)
    yield rows[1::2], rows[::2]
    yield rows[::2], rows[1::2]

# -- demos ----------------------------------------------------------
def demo(file, goal, of):
  names,*rows = csv(file)
  few  = random.sample(rows, min(the.budget, len(rows)))
  tbl  = Tbl([names, *few])
  strategy(Tree(tbl, goal(tbl), of))

def test_ytree():
  "show a tree for optimization (goals: + and - columns)"
  demo(the.file, yfun, Num)

def test_rtree():
  "show a tree for regression (goal: a numeric ! column)"
  demo(the.reg, klass, Num)

def test_ktree():
  "show a tree for classification (goal: a symbolic ! column)"
  demo(the.cls, klass, Sym)

def half(file):                # train table, test rows
  names,*rows = csv(file)
  random.shuffle(rows)
  n = min(1000, len(rows) // 2)
  return Tbl([names, *rows[:n]]), rows[n:2*n]

def test_regress():
  "error, as % of guessing the mean; why, for one row"
  tbl,rows = half(the.reg)
  y = klass(tbl); mu = mean(map(y, tbl.rows))
  model = Model(tbl, y, Num)
  err = 100 * (sum(abs(modelGuess(model, r) - y(r)) for r in rows) /
               sum(abs(mu - y(r)) for r in rows))
  print(cell(err), "% error\n")
  tactics(model, rows[0])
  print("actual:", y(rows[0]))
  assert err < 100

def test_classify():
  "% of rows given the right class; why, for one row"
  tbl,rows = half(the.cls)
  y = klass(tbl); guess = classify(tbl, y)
  def best(r): d = guess(r); return max(d, key=d.get)
  right = 100 * mean(best(r) == y(r) for r in rows)
  print(cell(right), "% right")
  model = Model(tbl, y, Sym)
  for k in model.tree.here.klasses():
    print(f"\n{k}"); tactics(model, rows[0], k, 100)
  print("\nguess:", best(rows[0]), "actual:", y(rows[0]))
  assert right > 50

def test_optimize():
  "what to change, for a few rows"
  tbl,rows = half(the.file)
  few = Tbl([tbl.names, *tbl.rows[:the.budget]])
  y   = yfun(few); new = optimize(few, y)
  mu  = mean(map(y, few.rows))
  for r in rows[:3]:
    print(f"\nnow {y(r):.0f} (0 = ideal, average = {mu:.0f})")
    for at,v in enumerate(new(r)):
      if v != r[at]: print(f"  {few.names[at]}: {r[at]} -> {v}")
  for r in rows:               # plans only use values that exist
    for at,v in enumerate(new(r)):
      assert v == r[at] or v in {r1[at] for r1 in few.rows}

# -- tests ----------------------------------------------------------
def test_coerce():
  "strings become numbers, bools, or stay strings"
  got = [coerce(s) for s in ("1", "2.5", "True", "a", "?")]
  print(got); assert got == [1, 2.5, True, "a", "?"]

def test_tbl():
  "show a summary of each column"
  tbl = Tbl(csv(the.file))
  for s,col in zip(tbl.names, tbl.cols): print(f"{s:8} {col}")
  assert all(at not in tbl.x for at in tbl.y)

def test_num():
  "mean is right; subtraction undoes addition"
  a, b = [2, 4, 4, 4], [5, 5, 7, 9]
  num  = adds(a + b, Num())
  less = num - adds(b, Num())
  print(num, less)
  assert num.mu == 5 and abs(less.mu - 3.5) < 1e-9

def test_sym():
  "symbols are counted; mid is the most common"
  sym = adds("aaab", Sym())
  print(sym); assert sym.has == dict(a=3, b=1) and sym.mid() == "a"

def test_bins():
  "each known value is in one range; bins know their rows"
  tbl   = Tbl(csv(the.cls))
  model = Model(tbl, klass(tbl), Sym)
  for n,r in enumerate(tbl.rows):
    ats = [b.at for b in modelBins(model, r) if b.test]
    assert sorted(ats) == [at for at in tbl.x if r[at] != "?"]
    assert all(n in b.rows for b in modelBins(model, r))
  print(len(model.columnBins), "column bins ok")

def test_totals():
  "column totals, plus the average, fix some of the error"
  tbl,_ = half(the.reg)
  y     = klass(tbl); model = Model(tbl, y, Num)
  mu    = model.tree.here.mu
  guess = lambda r: mu + sum(modelTotals(model, r).values())
  was   = mean((y(r) - mu)       ** 2 for r in tbl.rows)
  now   = mean((y(r) - guess(r)) ** 2 for r in tbl.rows)
  print(f"squared error {was:.1f} -> {now:.1f}"); assert now < was

def test_stats():
  "same, rank and auc do as they should"
  def normals(mu, sd): return [random.gauss(mu, sd) for _ in range(50)]
  a = normals(10, 2)
  assert same(a, [x + random.gauss(0, .1) for x in a])
  assert not same(a, [x + 3 for x in a])
  d = rank(dict(a=normals(10,1), b=normals(10.1,1),
                c=normals(15,1), d=normals(20,1)))
  print(d); assert d == dict(a=1, b=1, c=2, d=3)
  xs = [(s, s > 5) for s in range(10)]
  assert auc(xs) == 1 and auc([(1, w) for _,w in xs]) == .5

def test_xval():
  "ten near-halves, that hold every row once"
  xs = list(range(21)); folds = list(xval(xs))
  for train,test in folds: assert sorted(train + test) == xs
  print(len(folds), "folds ok"); assert len(folds) == 10

if __name__ == "__main__": cli(the, globals())
