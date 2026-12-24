#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
stats : say when two lists of numbers are too alike to tell apart;
        rank many lists; score a ranking against the truth.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 -m enuf.stats [OPTIONS] [COMMANDS]     (read left to right)

OPTIONS:
  -cliff   small effect, for Cliff's delta       = 0.195
  -conf    95% confidence, Kolmogorov-Smirnov    = 1.36

COMMANDS:"""
import random
from .lib import bisect, cli, le, settings

the = settings(__doc__)

# -- Same -----------------------------------------------------------------
def cliffs(xs, ys):
  "Cliff's delta, 0..1: how one-sided are x,y pairs? Needs sorted lists."
  d = sum(bisect(ys, x) - (len(ys) - bisect(ys, x, lt=le)) for x in xs)
  return abs(d) / (len(xs) * len(ys))

def ks(xs, ys):
  "Kolmogorov-Smirnov: largest gap between the cdfs of two sorted lists."
  n, m = len(xs), len(ys)
  d = max(abs(bisect(xs, v, lt=le) / n - bisect(ys, v, lt=le) / m)
          for v in xs + ys)
  return d / ((n + m) / (n * m)) ** .5

def same(xs, ys, cliff=.195, conf=1.36):
  "True if the difference is small (cliffs) or not significant (ks)."
  xs, ys = sorted(xs), sorted(ys)
  return cliffs(xs, ys) <= cliff or ks(xs, ys) <= conf

# -- Rank -----------------------------------------------------------------
def rank(d, cliff=.195, conf=1.36):
  "{name: rank} for {name: numbers}; 1 = lowest median; `same` lists tie."
  out, pool, r = {}, [], 1
  mid = lambda kv: sorted(kv[1])[len(kv[1]) // 2]
  for k, xs in sorted(d.items(), key=mid):
    if pool and not same(pool, xs, cliff, conf): r, pool = r + 1, []
    pool = pool + list(xs); out[k] = r
  return out

def auc(pairs):
  "Chance a wanted item outscores an unwanted; pairs of (score, wanted)."
  yes = [s for s, w in pairs if w]
  no = sorted(s for s, w in pairs if not w)
  n = sum(bisect(no, s) + bisect(no, s, lt=le) for s in yes)  # ties: half
  return n / (2 * len(yes) * len(no) + 1e-32)

# -- Tests ----------------------------------------------------------------
def test_same():
  "A list is the same as a slightly noisy copy; not as a shifted copy."
  random.seed(1)
  a = [random.gauss(10, 2) for _ in range(50)]
  near = [x + random.gauss(0, .1) for x in a]
  assert same(a, a, the.cliff, the.conf)
  assert same(a, near, the.cliff, the.conf)
  assert not same(a, [x + 3 for x in a], the.cliff, the.conf)

def test_rank():
  "Four treatments, two of them alike: three ranks."
  random.seed(1)
  g = lambda mu: [random.gauss(mu, 1) for _ in range(50)]
  d = dict(a=g(10), b=g(10.1), c=g(15), d=g(20))
  print(" ", ranks := rank(d, the.cliff, the.conf))
  assert ranks == dict(a=1, b=1, c=2, d=3)

def test_auc():
  "A perfect ranking scores 1, a reversed one 0, all ties .5."
  yes = [(s, s > 5) for s in range(10)]
  assert auc(yes) == 1 and auc([(-s, w) for s, w in yes]) == 0
  assert auc([(1, w) for _, w in yes]) == .5

if __name__ == "__main__": cli(the, globals())
