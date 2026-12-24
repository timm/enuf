#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
regress : classify's trees, with two changes: columns that predict y
          get more say; each leaf answers with its nearest row's y.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 -m enuf.regress [OPTIONS] [COMMANDS]   (read left to right)

OPTIONS:
  -file    csv data           = ~/gits/moot/optimize/misc/auto93.csv
  -repeats train:test splits  = 5
  -cuts    bins per x column  = 16
  -voters  how many trees     = 30
  -cap     train rows         = 1000
  -rows    rows sampled per file = 1000
  -dir     many csv files     = ~/gits/moot/optimize
  -jobs    processes, for -moot = 8

COMMANDS:"""
import random
from math import sqrt
from .classify import binned, distb, forest, perClass
from .data import add, adds, clone, disty, mean, Num, Tbl
from .lib import cli, csv, many, settings, shuffle, xval

the = settings(__doc__)

# -- Learn ----------------------------------------------------------------
def weight(its, at):
  "Correlation ratio, 0..1: how much of y's variance column `at` explains."
  g = {}
  for u, y in its: g[u[at]] = add(g.get(u[at], Num()), y)
  return max(0, 1 - sum(m2 for _, _, m2 in g.values())
                    / (adds(y for _, y in its)[2] + 1e-32))

def regress(tbl, y, rows=None, cap=1000, cuts=16, voters=30):
  "A function: row -> its guessed y."
  z, bins, its = binned(tbl, perClass(rows or tbl.rows, cap), y, cuts)
  w = {at: weight(its, at) + 1e-3 for at in z}; top = max(w.values())
  near = distb([(at, z[at] * sqrt(w[at] / top)) for at in z])
  few = lambda its: random.sample(its, min(16, len(its)))
  leaves = forest(z, its, 16, few, w, voters)
  def guess(row):
    u = bins(row)
    return mean(min(leaf, key=lambda it: near(it[0], u))[1]
                for leaf in leaves(u))
  return guess

# -- Tests ----------------------------------------------------------------
def test_weight():
  "Print how much each x column says about distance to the ideal."
  tbl = Tbl(csv(the.file))
  z, _, its = binned(tbl, tbl.rows, lambda r: disty(tbl, r), the.cuts)
  for at in z: print(f"  {weight(its, at):.2f}  {tbl.cols.names[at]}")
  assert all(0 <= weight(its, at) <= 1 for at in z)

def _regress(file):
  "MAE / MAE of guessing the mean, as a percent, on one file."
  random.seed(1)
  tbl = Tbl(csv(file)); tbl = clone(tbl, shuffle(tbl.rows)[:the.rows])
  y = lambda r: disty(tbl, r)
  maes = []
  for train, test in xval(tbl.rows, the.repeats):
    guess = regress(tbl, y, train, the.cap, the.cuts, the.voters)
    mu = mean(map(y, train))
    maes += [mean(abs(guess(r) - y(r)) for r in test)
             / (mean(abs(mu - y(r)) for r in test) + 1e-32)]
  return round(100 * mean(maes))

def test_regress():
  "MAE / MAE(mean), as a percent, on the.file over the.repeats splits."
  print(" ", m := _regress(the.file), the.file)
  assert m < 100

def test_moot():
  "MAE / MAE(mean) of every csv under the.dir, the.jobs at a time."
  maes = many(_regress, the.dir, the.jobs)
  assert maes[len(maes) // 2] < 100

if __name__ == "__main__": cli(the, globals())
