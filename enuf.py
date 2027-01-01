#!/usr/bin/env python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=69 :
"""
enuf.py : one model, used to classify, regress, optimize
(c)2027 Tim Menzies, <timm@ieee.org> MIT License

A bin is a group of rows: a node in a tree, or a range of a column.
1. Grow : make the bins.
2. Score: a bin's score is the share of its rows' errors it can fix.
3. Apply: a column's total, for one row, sums the scores of the bins
          that hold that row. Then, using the largest totals:
          - regress  adds them up;
          - classify adds them up, once per class;
          - optimize changes the columns with worse totals than in
            the best leaf.

USAGE: from enuf import *

OPTIONS:
  --seed    random number seed  = 1234567891
  --leaf    fewest rows in leaf = 3
  --bins    most bins per numeric column = 7
  --budget  rows to label       = 50
  --few     distrust bins with fewer rows     = 20
  --rounds  visits to each bin                = 5
  --rate    error fixed per visit, for numbers = 0.5
  --krate   error fixed per visit, for classes = 0.1
  --top     keep at least this many columns   = 5
  --part    or, if more, 1/part of them       = 3
  --tiny    hide splits worth under this %    = 3
  --show    width.decimals      = 6.0f
  --file    data, as csv = ~/gits/moot/optimize/misc/auto93.csv"""

import os, random, re, sys, traceback
from functools import cache
from math import ceil, exp
from types import SimpleNamespace as o

# -- read: text to settings, rows -----------------------------------
BIG = 1E32

def coerce(s):
  for f in (int, float):
    try: return f(s)
    except ValueError: pass
  return {"True": True, "False": False}.get(s, s)

def settings(txt):             # any "--key ... = value" in txt
  return {k: coerce(v) for k,v in
          re.findall(r"--(\w+)[^=\n]*= *(\S+)", txt)}

the = o(**settings(__doc__))

def pretty(x):                 # any nested thing, as a string
  if type(x) is float: return format(x, the.show).strip()
  if type(x) is dict:
    kvs = [f"{k}: {pretty(v)}" for k,v in x.items()]
    return "{" + ", ".join(kvs) + "}"
  if type(x) in (list,tuple,set):
    return "[" + ", ".join(map(pretty, x)) + "]"
  return str(x)

def cell(x):                   # x, padded to the.show's width
  w = int(the.show.split(".")[0] or 6)
  return f"{x[:w] if type(x) is str else pretty(x):>{w}}"

def csv(f):
  with open(os.path.expanduser(f), encoding="utf-8") as fp:
    for line in fp:
      if s1 := line.strip():
        yield tuple(coerce(s2.strip()) for s2 in s1.split(","))

def adds(vs, i):
  for v in vs: i.add(v)
  return i

# -- classes: anything polymorphic ----------------------------------
class Pretty:
  def __repr__(i): return i.__class__.__name__ + pretty(i.__dict__)

class Num(Pretty):
  def __init__(i)  : i.n, i.mu, i.m2 = 0, 0, 0
  def __sub__(i, j):           # i, without the things in j
    k    = Num()
    k.n  = i.n - j.n
    k.mu = (i.n*i.mu - j.n*j.mu) / k.n
    k.m2 = i.m2 - j.m2 - (j.mu - k.mu)**2 * j.n*k.n/i.n
    return k
  def add(i, v):
    i.n  += 1
    d     = v - i.mu
    i.mu += d / i.n
    i.m2 += d * (v - i.mu)
  def spread(i): return i.m2   # n * variance
  def mid(i)   : return i.mu
  def mean(i, _)   : return i.mu
  # Classes need one set of scores each. Numbers need just one set.
  # So numbers act like one class, with no name: hence, [None].
  def klasses(i)   : return [None]
  def error(i, v, _) : return v - i.mu
  def rate(i)      : return the.rate
  def gap(i, a, b) : return abs(norm(i, a) - norm(i, b))
  def show(i)  : return cell(i.mu)
  def ranges(i, vs):           # at most BINS ranges, lo <= v < hi
    vs   = sorted(vs)
    cuts = vs[::max(1, len(vs) // the.bins)][:the.bins]
    cuts = [-BIG, *sorted(set(cuts))[1:], BIG]
    return zip(cuts, cuts[1:])
  def splits(i, xys, of):      # yes if lo <= x < hi
    xys, yes = sorted(xys, key=lambda xy: xy[0]), of()
    ok = {lo for lo,_ in i.ranges(x for x,_ in xys)}
    for n,(x,y) in enumerate(xys):
      if x in ok and x != xys[n-1][0]: yield yes, -BIG, x
      yes.add(y)

class Sym(Pretty):
  def __init__(i): i.n, i.has = 0, {}
  def __sub__(i, j):
    k     = Sym()
    k.n   = i.n - j.n
    k.has = {x: n - j.has.get(x, 0) for x,n in i.has.items()}
    return k
  def add(i, v): i.n += 1; i.has[v] = i.has.get(v, 0) + 1
  def spread(i): return i.n - sum(n*n for n in i.has.values()) / i.n
  def mid(i)   : return max(i.has, key=i.has.get)
  def mean(i, k)   : return i.has.get(k, 0) / i.n # frequency
  def klasses(i)   : return list(i.has)
  def error(i, v, k) : return (v == k) - i.mean(k)
  def rate(i)      : return the.krate
  def gap(i, a, b) : return a != b
  def show(i): k = i.mid(); return f"{cell(100*i.has[k]/i.n)}% {k}"
  def ranges(i, vs): return ((v, v) for v in dict.fromkeys(vs))
  def splits(i, xys, of):      # yes if x == lo == hi
    seen = {}
    for x,y in xys: seen.setdefault(x, of()).add(y)
    for x,yes in seen.items(): yield yes, x, x

class Tbl(Pretty):
  def __init__(i, src):        # first row of src is the names
    i.names, *rows = src
    i.rows = []
    i.cols = [Num() if s[0].isupper() else Sym() for s in i.names]
    at_s   = list(enumerate(i.names))
    i.x    = [at for at,s in at_s if s[-1] not in "+-!X"] # x columns
    i.y    = [at for at,s in at_s if s[-1] in "+-"]       # goals (+ or -)
    adds(rows, i)
  def add(i, row):
    i.rows.append(row)
    for col,v in zip(i.cols, row):
      if v != "?": col.add(v)

# -- goals: row to y value ------------------------------------------
def norm(num, v):
  z = (v - num.mu) / ((num.m2 / max(1, num.n - 1)) ** .5 + 1E-32)
  return 1 / (1 + exp(-1.7 * max(-3, min(3, z))))

def yfun(tbl):                 # optimize: 0..100, ideal=0
  # y(r) = 100 * √( Σj (v'j - wj)² / |y| )                  (Eq. 4)
  ys = [(at, tbl.names[at][-1] == "+") for at in tbl.y]
  def d2h(row):
    d = [norm(tbl.cols[at], row[at]) - best for at,best in ys]
    return 100 * (sum(x*x for x in d) / len(d)) ** .5
  return cache(d2h)

def klass(tbl):                # regress, classify: the ! column
  at = [s[-1] for s in tbl.names].index("!")
  return lambda r: r[at]

# -- model: grow, then score; then the tasks apply it to rows ------
def Model(tbl, goalFun=None, goalType=None): # type= Num or Sym
  model = o(tbl=tbl,
            tree=Tree(tbl, goalFun, goalType),
            columnBins=modelColumnBins(tbl))
  return modelScore(model, goalFun)

# -- 1. grow: make the bins ----------------------------------------
def Tree(tbl, goalFun, goalType, at=None): # at = column tested
  tree = o(tbl=tbl, bin=Bin(at),
           here=adds(map(goalFun, tbl.rows), goalType()),
           split=treeSplit(tbl, goalFun, goalType), # None if leaf
           yes=None, no=None)                       # subtrees
  if tree.split:
    yes, no = Tbl([tbl.names]), Tbl([tbl.names])
    for r in tbl.rows: (yes if has(tree.split, r) else no).add(r)
    tree.yes = Tree(yes, goalFun, goalType, tree.split[0])
    tree.no  = Tree(no,  goalFun, goalType, tree.split[0])
  return tree

def treeSplit(tbl, goalFun, goalType): # removes most spread
  # spread(b) - (|b1|*spread(b1) + |b2|*spread(b2)) / |b|     (Eq. 3)
  # (here, all spreads are already multiplied by their |b|)
  most, out = 1E-12, None
  for at in tbl.x:
    xys = [(r[at], goalFun(r)) for r in tbl.rows if r[at] != "?"]
    all = adds((v for _,v in xys), goalType())
    for yes,lo,hi in tbl.cols[at].splits(xys, goalType):
      if min(yes.n, all.n - yes.n) >= the.leaf:
        gain = all.spread() - yes.spread() - (all - yes).spread()
        if gain > most: most, out = gain, (at, lo, hi)
  return out

def has(test, row):
  at, lo, hi = test
  if row[at] == "?": return False
  return row[at] == lo if lo == hi else lo <= row[at] < hi

def modelColumnBins(tbl):      # bins, from ranges of each column
  return [Bin(at, (at, lo, hi)) for at in tbl.x
          for lo,hi in tbl.cols[at].ranges(
                         r[at] for r in tbl.rows if r[at] != "?")]

def Bin(at, test=None):        # rows and score are filled in later
  return o(at=at, test=test, rows=[], score={})

# -- 2. score: how much of its rows' errors can each bin fix? ------
def modelScore(model, goalFun):
  # at first, error(r) = y(r) - μ                             (Eq. 5)
  rows, here = model.tbl.rows, model.tree.here
  for n,row in enumerate(rows):
    for b in modelBins(model, row): b.rows.append(n)
  bins = modelScoreOrder(model)
  for k in here.klasses():
    error = [here.error(goalFun(r), k) for r in rows]
    modelScoreFix(bins, error, here.rate(), k)
  return model

def modelBins(model, row):     # the bins that hold this row
  tree = model.tree
  while tree.split:
    tree = tree.yes if has(tree.split, row) else tree.no
    yield tree.bin
  yield from (b for b in model.columnBins if has(b.test, row))

def modelScoreOrder(model):    # tree bins, then column bins
  tree = [t.bin for t in treeNodes(model.tree) if t.bin.rows]
  cols = [b for b in model.columnBins if b.rows] # most rows first
  return tree + sorted(cols, key=lambda b: (-len(b.rows), b.rows[0]))

def treeNodes(tree):           # parents before children
  yield tree
  if tree.split:
    yield from treeNodes(tree.yes)
    yield from treeNodes(tree.no)

def modelScoreFix(bins, error, rate, k): # the one rule, all tasks
  # d(b) = RATE * Σ[r∈b] error(r)/|b| * |b|/(|b| + FEW)       (Eq. 6)
  # score(b) ← score(b) + d(b); error(r) ← error(r) - d(b)     (Eq. 7)
  for b in bins: b.score[k] = 0
  for _ in range(the.rounds):
    for b in bins:
      size    = len(b.rows)
      average = sum(error[n] for n in b.rows) / size
      support = size / (size + the.few)
      d = rate * average * support
      b.score[k] += d
      for n in b.rows: error[n] -= d

# -- 3. apply: use the scores of the bins that hold one row --------
def regress(tbl, y):           # row -> number
  model = Model(tbl, goalFun=y, goalType=Num)
  return lambda row: modelGuess(model, row)

def classify(tbl, y):          # row -> {class: total}
  model = Model(tbl, goalFun=y, goalType=Sym)
  return lambda row: {k: modelGuess(model, row, k)
                      for k in model.tree.here.klasses()}

def modelGuess(model, row, k=None): # average, plus top totals
  # guess(r) = μ + Σa total(a,r), for the top columns a       (Eq. 9)
  return model.tree.here.mean(k) + sum(
           modelTop(model, modelTotals(model, row, k)).values())

def modelTop(model, totals):   # just the largest totals
  # keep = max(TOP, ⌈|x|/PART⌉)                              (Eq. 10)
  keep = max(the.top, ceil(len(model.tbl.x) / the.part))
  ats  = sorted(totals, key=lambda at: -abs(totals[at]))
  return {at: totals[at] for at in ats[:keep] if totals[at]}

def modelTotals(model, row, k=None): # {column: total}
  # total(a,r) = Σ score(b), for bins b∋r that test a         (Eq. 8)
  out = {}
  for b in modelBins(model, row):
    out[b.at] = out.get(b.at, 0) + b.score.get(k, 0)
  return out

def optimize(tbl, y):          # row -> better row
  model = Model(tbl, goalFun=y, goalType=Num)
  want  = optimizeMiddle(tbl, optimizeLeaf(model.tree))
  goal  = modelTotals(model, want)
  def plan(row):
    worse = {at: s - goal.get(at, 0)
             for at,s in modelTotals(model, row).items()
             if s > goal.get(at,0) and want[at] not in ("?",row[at])}
    new = modelTop(model, worse)
    return [want[at] if at in new else v for at,v in enumerate(row)]
  return plan

def optimizeLeaf(tree):        # at each split, take the better half
  while tree.split:            # better = less distance to the ideal
    yes, no = tree.yes, tree.no
    tree = yes if yes.here.mu <= no.here.mu else no
  return tree

def optimizeMiddle(tbl, leaf): # leaf's middle row, using seen values
  return [optimizeSnap(tbl, at, col.mid())
          if at in tbl.x and col.n else "?"
          for at,col in enumerate(leaf.tbl.cols)]

def optimizeSnap(tbl, at, v):  # nearest value seen in column
  return min((r[at] for r in tbl.rows if r[at] != "?"),
             key=lambda u: tbl.cols[at].gap(u, v))

# -- explain: all the data (strategy), one row (tactics) -----------
def strategy(tree, txt="", lvl=0, root=None):
  root  = root or tree         # skips splits that matter little
  tbl   = tree.tbl
  goals = {tbl.names[at]: tbl.cols[at].mid() for at in tbl.y}
  big   = strategyShare(tree, root)
  if lvl == 0:
    y = ([s for s in tbl.names if s[-1] == "!"] or ["d2h"])[0]
    w = len(tree.here.show())
    print(f"{y[:w]:>{w}} {'n':>4} {'%':>4}", *map(cell, goals))
  print(f"{tree.here.show()} {tree.here.n:4}",
        f"{big:4.0f}" if big >= the.tiny else "    ",
        *map(cell, goals.values()),
        f" {'|  ' * (lvl-1)}{txt}")
  if tree.split and big >= the.tiny:
    at, lo, hi = tree.split
    a, b = ("==", "!=") if lo == hi else ("<", ">=")
    strategy(tree.yes, f"{tbl.names[at]} {a} {hi}", lvl+1, root)
    strategy(tree.no,  f"{tbl.names[at]} {b} {hi}", lvl+1, root)

def strategyShare(tree, root): # % of root's spread removed below
  some = sum(map(strategyWorth, treeNodes(tree)))
  return 100 * some / (root.here.spread() + 1E-32)

def strategyWorth(tree):       # spread removed by this split
  if not tree.split: return 0
  return tree.here.spread() - (tree.yes.here.spread() +
                               tree.no.here.spread())

def tactics(model, row, k=None, scale=1): # why that guess?
  v = model.tree.here.mean(k)
  print(f"{'':>8} {scale*v:8.1f}  start: the average")
  for at,d in modelTop(model, modelTotals(model, row, k)).items():
    v += d
    print(f"{scale*d:+8.1f} {scale*v:8.1f} ",
          f"{model.tbl.names[at]} = {row[at]}")

# -- main: run the command line ------------------------------------
def cli(the, g):               # g = globals() of the calling file
  d, todo, bad = vars(the), sys.argv[1:] or ["-h"], 0
  eg = {k[5:]: f for k,f in g.items() if k[:5] == "test_"}
  while todo:
    k = todo.pop(0).lstrip("-")
    if   k == "h"        : print(g["__doc__"]); cliAbout(eg)
    elif k == "all"      : todo = [*eg, *todo]
    elif k in eg         : bad += cliRun(eg[k], the, f"\n# {k}\n")
    elif k in d and todo : d[k] = coerce(todo.pop(0))
    else                 : sys.exit(f"unknown {k} (try -h)")
  sys.exit(bad)

def cliRun(f, the, pre=""):
  print(pre, end=""); random.seed(the.seed)
  try: f(); return 0
  except Exception: traceback.print_exc(); return 1

def cliAbout(eg):
  for k,f in eg.items(): print(f"  --{k:9} {f.__doc__}")

if __name__ == "__main__": cli(the, globals())
