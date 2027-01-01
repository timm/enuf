#!/usr/bin/env python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=69 :
"""
inc.py : learn one row at a time: classify, regress, optimize
(c)2027 Tim Menzies, <timm@ieee.org> MIT License

For each row: put its cells into bins; in each bin, remember how far
y was from the mean y seen so far. Also, keep the center of the best
rows. When a better row comes along, push that center towards it.

EQUATIONS (x = one cell; y = the goal, less is better):
  eq1  mean   mu += (v - mu)/n;  sd = sqrt(m2/(n-1))
  eq2  bin    int(bins * norm(x));  norm(x) = 1/(1 + exp(-1.7*z)),
              z = (x - mu)/sd, kept to -3..3
  eq3  y      100 * sqrt(mean((norm(goal) - ideal)^2)), ideal = 0,1
  eq4  score  n/(n + prior) * mean(y - mu), over the n rows in a bin
  eq5  guess  mu + w*t, where t = sum of the largest scores, and
              w = sum(d*t)/sum(t*t), d = y - mu
  eq6  best   best += push*(x - best), if y beats the best y so far
  eq7  gain   score(now) - score(best), if we move x to best
In eq3, y is for optimizing. To regress, y is the "!" column. To
classify, y = 1 or 0 (is this row in class k?), and w = 1.

USAGE: ./inc.py [OPTIONS] [COMMANDS]    (read left to right)

OPTIONS:
  --seed    random number seed                   = 1234567891
  --bins    bins per numeric column              = 7
  --prior   distrust bins with fewer rows        = 5
  --push    how far to move towards a better row = 0.5
  --top     keep at least this many columns      = 5
  --part    or, if more, 1/part of them          = 3
  --budget  rows to label, when optimizing       = 50
  --opt     data = ~/gits/moot/optimize/misc/auto93.csv
  --reg     data = ~/gits/moot/regression/housing.csv
  --cls     data = ~/gits/moot/classify/diabetes.csv

COMMANDS:
  --all       run all of the following"""

import os, random, re, sys, traceback
from functools import cache
from math import ceil, exp
from types import SimpleNamespace as o

# ---- 0. DATA: text to rows, tables, goals -------------------------
def coerce(s):
  for f in (int, float):
    try: return f(s)
    except ValueError: pass
  return s

the = o(**{k: coerce(v) for k,v in
           re.findall(r"--(\w+)[^=\n]*= *(\S+)", __doc__)})

def csv(file):
  with open(os.path.expanduser(file), encoding="utf-8") as fp:
    for line in fp:
      if line.strip():
        yield [coerce(s.strip()) for s in line.split(",")]

class Num:
  def __init__(i): i.n, i.mu, i.m2 = 0, 0, 0

  def add(i, v):               # eq1: mu += (v - mu)/n
    i.n  += 1
    d     = v - i.mu
    i.mu += d / i.n
    i.m2 += d * (v - i.mu)

  def norm(i, v):              # eq2: 0..1 = 1/(1 + exp(-1.7*z))
    z = (v - i.mu) / ((i.m2 / max(1, i.n - 1))**.5 + 1E-32)
    return 1 / (1 + exp(-1.7 * max(-3, min(3, z))))

class Tbl:                     # cols: Num, or None for symbols
  def __init__(i, names, rows=()):
    i.names, i.rows = names, list(rows)
    i.cols = [Num() if s[0].isupper() else None for s in names]
    i.x    = [at for at,s in enumerate(names) if s[-1] not in "+-!X"]
    i.y    = [at for at,s in enumerate(names) if s[-1] in "+-"]

def klass(tbl):                # regress, classify: the ! column
  at = [s[-1] for s in tbl.names].index("!")
  return lambda row: row[at]

def yfun(tbl):                 # eq3: 100*sqrt(mean((norm - ideal)^2))
  goals = [(at, Num(), tbl.names[at][-1] == "+") for at in tbl.y]
  for at,num,_ in goals:
    for row in tbl.rows:
      if row[at] != "?": num.add(row[at])
  def d2h(*row):
    d = [num.norm(row[at]) - best for at,num,best in goals]
    return 100 * (sum(x*x for x in d) / len(d))**.5
  memo = cache(d2h)
  return lambda row: memo(*row)

# ---- INC: the loop. Guess, then learn, then forget the row --------
def inc(tbl, y):
  i = Inc(tbl.names)
  for row in tbl.rows: i.add(row, y(row))
  return i

class Inc:
  def __init__(i, names):
    tbl        = Tbl(names)
    i.cols,i.x = tbl.cols, tbl.x
    i.dt, i.tt = 0, 1E-32      # how well do the guesses predict y?
    i.y        = Num()         # all the ys seen so far
    i.bins     = {}            # {(column, bin): Num of y - mu}
    i.best     = {}            # {column: center of the best rows}
    i.good     = None          # the y of that center

  def add(i, row, y):
    guess = i.guess(row)       # 1. what do we expect?
    i.add_trust(guess, y)      # 2. was that any good?
    i.add_mean(row, y)         # 3. what is normal?
    i.add_bins(row, y)         # 4. which cells go with odd ys?
    i.add_best(row, y)         # 5. where are the best rows?

  def known(i, row): return [(at, row[at]) for at in i.x if row[at] != "?"]

  # ---- 1. GUESS: {column: score}, just the largest ----------------
  def guess(i, row): return i.top(i.scores(row))

  def scores(i, row): return {at: i.score(at, v) for at,v in i.known(row)}

  def score(i, at, v):         # eq4: n/(n + prior) * mean(y - mu)
    num = i.bins.get(i.bin(at, v)) or Num()
    return num.mu * num.n / (num.n + the.prior)

  def top(i, scores):
    keep = max(the.top, ceil(len(i.x) / the.part))
    return dict(sorted(scores.items(), key=lambda kv: -abs(kv[1]))[:keep])

  # ---- 2. TRUST: columns overlap; so learn to shrink their sum ----
  def add_trust(i, guess, y):  # eq5: sum(d*t), sum(t*t)
    t = sum(guess.values())
    d = y - i.y.mu if i.y.n else 0
    i.dt += d*t
    i.tt += t*t

  def trust(i): return i.dt / i.tt  # eq5: w = sum(d*t)/sum(t*t)

  # ---- 3. MEAN: mu, sd of y and of each numeric column ------------
  def add_mean(i, row, y):     # eq1, for y and each x
    i.y.add(y)
    for at,v in i.known(row):
      if i.cols[at]: i.cols[at].add(v)

  # ---- 4. BINS: how far is y from its mean, in each bin? ----------
  def add_bins(i, row, y):     # eq4: update mean(y - mu)
    for at,v in i.known(row):
      i.bins.setdefault(i.bin(at, v), Num()).add(y - i.y.mu)

  def bin(i, at, v):           # eq2: int(bins * norm(x))
    num = i.cols[at]
    return at, int(the.bins * num.norm(v)) if num else v

  # ---- 5. BEST: if y is better, push the center towards this row --
  def add_best(i, row, y):     # eq6: best += push*(x - best)
    def push(a, b): return a + the.push * (b - a)
    if i.good is None or y < i.good:
      i.good = y if i.good is None else push(i.good, y)
      for at,v in i.known(row):
        i.best[at] = push(i.best.get(at, v), v) if i.cols[at] else v

# ---- TASKS: explain a row, then answer from that ------------------
# xxx_why explains one row. Answers come only from those scores.
def total(start, scores):      # eq5: mu + w*t (w is in the scores)
  return start + sum(scores.values())

# ---- REGRESS: start, plus scores ----------------------------------
def regress(tbl, y):           # row -> number
  why = regress_why(tbl, y)
  return lambda row: total(*why(row))

def regress_why(tbl, y):       # row -> start, {column: score}
  i = inc(tbl, y); w = i.trust()
  return lambda row: (i.y.mu, {at: w*s for at,s in i.guess(row).items()})

# ---- CLASSIFY: each class gets a vote -----------------------------
def classify(tbl, y):          # row -> {class: total}
  why = classify_why(tbl, y)
  return lambda row: {k: total(*why1) for k,why1 in why(row).items()}

def classify_why(tbl, y):      # row -> {class: (start, scores)}
  incs = {k: inc(tbl, lambda row: 1.0 * (y(row) == k))
          for k in dict.fromkeys(map(y, tbl.rows))}
  return lambda row: {k: (i.y.mu, i.guess(row))
                      for k,i in incs.items()}

# ---- OPTIMIZE: move to the best center ----------------------------
def optimize(tbl, y):          # row -> better row
  why = optimize_why(tbl, y)
  def plan(row):
    new = why(row)
    return [new[at][1] if at in new else v for at,v in enumerate(row)]
  return plan

def optimize_why(tbl, y):      # row -> {column: (gain, new value)}
  i = inc(tbl, y)
  def why(row):
    now  = i.scores(row)
    gain = {at: now.get(at, 0) - i.score(at, v)  # eq7
            for at,v in i.best.items() if v != row[at]}
    return {at: (s, i.best[at]) for at,s in i.top(gain).items()}
  return why

# ---- DEMOS: run with --regress, --classify, --optimize ------------
def half(file):                # train table, test rows
  names,*rows = csv(file)
  random.shuffle(rows)
  n = min(1000, len(rows) // 2)
  return Tbl(names, rows[:n]), rows[n:2*n]

def test_regress():
  "error, as % of guessing the mean; why, for one row"
  tbl,rows = half(the.reg); y = klass(tbl); why = regress_why(tbl, y)
  mu  = sum(map(y, tbl.rows)) / len(tbl.rows)
  err = 100 * (sum(abs(total(*why(r)) - y(r)) for r in rows) /
               sum(abs(mu - y(r)) for r in rows))
  print(f"{err:.0f} % error\n")
  v,scores = why(rows[0])
  print(f"{'':8} {v:8.1f}  start: the average")
  for at,s in scores.items():
    v += s
    print(f"{s:+8.1f} {v:8.1f}  {tbl.names[at]} = {rows[0][at]}")
  print("actual:", y(rows[0])); assert err < 100

def test_classify():
  "% of rows given the right class"
  tbl,rows = half(the.cls); y = klass(tbl); f = classify(tbl, y)
  def guess(r): d = f(r); return max(d, key=d.get)
  right = 100 * sum(guess(r) == y(r) for r in rows) / len(rows)
  print(f"{right:.0f} % right"); assert right > 50

def test_optimize():
  "what to change, for a few rows"
  tbl,rows = half(the.opt)
  few = Tbl(tbl.names, tbl.rows[:the.budget])
  y   = yfun(few); why = optimize_why(few, y)
  for r in rows[:3]:
    print(f"\nnow {y(r):.0f} (0 = ideal)")
    for at,(s,v) in why(r).items():
      v = f"{v:.1f}" if type(v) is float else v
      print(f"  {s:5.1f}  {tbl.names[at]}: {r[at]} -> {v}")

# ---- MAIN: run the command line -----------------------------------
def cli():
  d, todo, bad = vars(the), sys.argv[1:] or ["-h"], 0
  eg = {k[5:]: f for k,f in globals().items() if k[:5] == "test_"}
  while todo:
    k = todo.pop(0).lstrip("-")
    if   k == "h"       : cli_about(eg)
    elif k == "all"     : todo = [*eg, *todo]
    elif k in eg        : bad += cli_run(k, eg[k])
    elif k in d and todo: d[k] = coerce(todo.pop(0))
    else                : sys.exit(f"unknown {k} (try -h)")
  sys.exit(bad)

def cli_about(eg):
  print(__doc__)
  for k,f in eg.items(): print(f"  --{k:9} {f.__doc__}")

def cli_run(k, f):             # 0 if ok, 1 if it crashed
  print(f"\n# {k}"); random.seed(the.seed)
  try: f(); return 0
  except Exception: traceback.print_exc(); return 1

if __name__ == "__main__": cli()
