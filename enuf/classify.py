#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
classify : bin the x values; grow many small trees, each on half the
           rows and a few columns; let the leaves a row reaches vote.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 -m enuf.classify [OPTIONS] [COMMANDS]  (read left to right)

OPTIONS:
  -file    csv data             = ~/gits/moot/classify/diabetes.csv
  -repeats train:test splits    = 5
  -cuts    bins per x column    = 16
  -voters  how many trees       = 30
  -cap     train rows per class = 200
  -test    test rows per split  = 1000
  -dir     many csv files       = ~/gits/moot/classify
  -jobs    processes, for -moot = 8

COMMANDS:"""
import random
from math import ceil, sqrt
from .data import adds, mean, minkowski, o, Sym, Tbl, within, xbins
from .stats import auc
from .lib import cli, csv, many, settings, shuffle, xval

the = settings(__doc__)

# -- Bins -----------------------------------------------------------------
MISSING = -1                # the bin label of "?"; real labels are >= 0

def binned(tbl, rows, y, cuts=16):
  "Column scales; a function row -> {at: label}; rows as (labels, y)."
  all = {at: [] for at in tbl.cols.x}
  for at, lo, hi in xbins(tbl, cuts): all[at] += [(lo, hi)]
  def label(at, v):                 # which of this column's bins holds v?
    return next((i for i, (lo, hi) in enumerate(all[at])
                 if within(v, lo, hi)), MISSING)
  z = {at: 1 if type(tbl.cols.all[at]) is Sym else 1 / (cuts - 1)
       for at in all}
  bins = lambda r: {at: label(at, r[at]) for at in all}
  return z, bins, [(bins(r), y(r)) for r in rows if y(r) != "?"]

def distb(cols, p=2):
  "A function: distance between two binned rows, over (at, scale) cols."
  def gap(s, a, b):
    if a == b: return 0                         # same bin; both unknown
    if a == MISSING or b == MISSING: return 1   # one unknown: far
    return min(1, abs(a - b) * s)
  return lambda u, v: minkowski((gap(s, u[at], v[at])
                                 for at, s in cols), p)

# -- Trees ----------------------------------------------------------------
def tree(its, dist, stop, leaf):
  "Split at the median distance to a random pole, till `stop` are left."
  pole = random.choice(its)[0]
  ds = [(dist(pole, it[0]), it) for it in its]
  cut = sorted(d for d, _ in ds)[len(ds) // 2]
  near = [it for d, it in ds if d < cut]
  if len(its) <= stop or not near: return leaf(its)
  far = [it for d, it in ds if d >= cut]
  return o(pole=pole, cut=cut, near=tree(near, dist, stop, leaf),
                               far=tree(far, dist, stop, leaf))

def forest(z, its, stop, leaf, w=None, voters=30):
  "Many trees, each on half of `its` and sqrt(n) columns (favoring w)."
  def view():
    key = lambda at: random.random() ** (1 / w[at] if w else 1)
    dist = distb([(at, z[at]) for at in
                  sorted(z, key=key)[-ceil(sqrt(len(z))):]])
    half = random.sample(its, max(1, len(its) // 2))
    return dist, tree(half, dist, stop, leaf)
  views = [view() for _ in range(voters)]
  def leaves(u):
    for dist, node in views:
      while type(node) is o:
        node = node.near if dist(node.pole, u) < node.cut else node.far
      yield node
  return leaves

# -- Learn ----------------------------------------------------------------
def perClass(rows, n, key=lambda r: 0):
  "Shuffled rows, keeping at most n per class (as named by key)."
  seen, out = {}, []
  for r in shuffle(rows):
    k = key(r); seen[k] = seen.get(k, 0) + 1
    if seen[k] <= n: out += [r]
  return out

def classify(tbl, rows=None, y=None, cap=200, cuts=16, voters=30):
  "A function: row -> {class: votes}; the guess is the most voted."
  y = y or (lambda r: r[tbl.cols.klass])
  rows = perClass(rows or tbl.rows, cap, y)
  z, bins, its = binned(tbl, rows, y, cuts)
  share = lambda its: {k: n / len(its) for k, n in
                       adds((k for _, k in its), Sym()).items()}
  leaves = forest(z, its, 4, share, voters=voters)
  def votes(row):
    out = {}
    for leaf in leaves(bins(row)):
      for k, v in leaf.items(): out[k] = out.get(k, 0) + v
    return out
  return votes

# -- Tests ----------------------------------------------------------------
def test_binned():
  "Every x value gets a small integer label; '?' gets MISSING."
  tbl = Tbl(csv(the.file))
  z, bins, its = binned(tbl, tbl.rows, lambda r: 0, the.cuts)
  print(" ", tbl.rows[0], "\n ", its[0][0])
  assert all(v >= MISSING for u, _ in its for v in u.values())

def _classify(file):
  "Mean AUC, as a percent, on one file; None if it names no class."
  tbl = Tbl(csv(file)); at = tbl.cols.klass
  if at is None: return None
  aucs = []
  for train, test in xval(tbl.rows, the.repeats):
    votes = classify(tbl, train, None, the.cap, the.cuts, the.voters)
    got = [(votes(r), r[at]) for r in test[:the.test] if r[at] != "?"]
    aucs += [mean(auc([(v.get(c, 0), k == c) for v, k in got])
                  for c in {k for _, k in got})]   # one class vs the rest
  return round(100 * mean(aucs))

def test_classify():
  "AUC, as a percent, on the.file over the.repeats splits."
  print(" ", a := _classify(the.file), the.file)
  assert a > 50

def test_moot():
  "AUC of every csv under the.dir, the.jobs files at a time."
  aucs = many(_classify, the.dir, the.jobs)
  assert aucs[len(aucs) // 2] > 50

if __name__ == "__main__": cli(the, globals())
