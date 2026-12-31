#!/usr/bin/env python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=69 :
"""
enuf.py : grow one tree, then use it to classify, regress, optimize
(c)2027 Tim Menzies, <timm@ieee.org> MIT License

USAGE: from enuf import *         (for demos, see enuf_eg.py)

OPTIONS:
  --seed    random number seed  = 1234567891
  --leaf    fewest rows in leaf = 3
  --bins    most bins per numeric column = 7
  --budget  rows to label       = 50
  --doubt   distrust branches with fewer rows = 5
  --few     distrust bins with fewer rows     = 20
  --rounds  visits to each bin                = 5
  --rate    error fixed per visit             = 0.1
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
  def gap(i, a, b) : return abs(norm(i, a) - norm(i, b))
  def show(i)  : return cell(i.mu)
  def splits(i, xys, of):      # yes if lo <= x < hi
    xys, yes = sorted(xys, key=lambda xy: xy[0]), of()
    size = max(1, len(xys) // the.bins)
    ok   = {x for x,_ in xys[::size][:the.bins]}
    for n,(x,y) in enumerate(xys):
      if n and x != xys[n-1][0] and x in ok: yield yes, -BIG, x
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
  def gap(i, a, b) : return a != b
  def show(i):
    k = i.mid(); return f"{cell(100*i.has[k] / i.n)}% {k}"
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
    i.x    = [at for at,s in at_s if s[-1] not in "+-!X"]
    i.y    = [at for at,s in at_s if s[-1] in "+-"]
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
  ys = [(at, tbl.names[at][-1] == "+") for at in tbl.y]
  def d2h(row):
    d = [norm(tbl.cols[at], row[at]) - best for at,best in ys]
    return 100 * (sum(x*x for x in d) / len(d)) ** .5
  return cache(d2h)

def klass(tbl):                # regress, classify: the ! column
  at = [s[-1] for s in tbl.names].index("!")
  return lambda r: r[at]

# -- tree: split, recurse, show -------------------------------------
def splits(tbl, y, of):        # {column: (gain, best split)}
  out = {}
  for at in tbl.x:
    xys  = [(r[at], y(r)) for r in tbl.rows if r[at] != "?"]
    all  = adds((v for _,v in xys), of())
    most = 1E-12
    for yes,lo,hi in tbl.cols[at].splits(xys, of):
      if min(yes.n, all.n - yes.n) >= the.leaf:
        gain = all.spread() - yes.spread() - (all - yes).spread()
        if gain > most: most, out[at] = gain, (gain, (at, lo, hi))
  return out

def Tree(tbl, y, of):          # of = Num or Sym; summarizes y
  tree = o(here=adds(map(y, tbl.rows), of()), tbl=tbl,
           seen=splits(tbl, y, of), bin=None)
  if tree.seen:
    tree.bin = max(tree.seen.values(), key=lambda gc: gc[0])[1]
    yes, no = Tbl([tbl.names]), Tbl([tbl.names])
    for r in tbl.rows: (yes if has(tree.bin, r) else no).add(r)
    tree.yes = Tree(yes, y, of)
    tree.no  = Tree(no,  y, of)
  return tree

def has(bin, row):
  at, lo, hi = bin
  if row[at] == "?": return False
  return row[at] == lo if lo == hi else lo <= row[at] < hi

def worth(tree):               # spread removed by this split
  if not tree.bin: return 0
  return tree.here.spread() - (tree.yes.here.spread() +
                               tree.no.here.spread())

def share(tree, root):         # % of root's spread removed below
  some = sum(map(worth, nodes(tree)))
  return 100 * some / (root.here.spread() + 1E-32)

def show(tree, txt="", lvl=0, root=None):
  root  = root or tree         # skips splits that matter little
  tbl   = tree.tbl
  goals = {tbl.names[at]: tbl.cols[at].mid() for at in tbl.y}
  big   = share(tree, root)
  if lvl == 0:
    y = ([s for s in tbl.names if s[-1] == "!"] or ["d2h"])[0]
    w = len(tree.here.show())
    print(f"{y[:w]:>{w}} {'n':>4} {'%':>4}", *map(cell, goals))
  print(f"{tree.here.show()} {tree.here.n:4}",
        f"{big:4.0f}" if big >= the.tiny else "    ",
        *map(cell, goals.values()),
        f" {'|  ' * (lvl-1)}{txt}")
  if tree.bin and big >= the.tiny:
    at, lo, hi = tree.bin
    a, b = ("==", "!=") if lo == hi else ("<", ">=")
    show(tree.yes, f"{tbl.names[at]} {a} {hi}", lvl+1, root)
    show(tree.no,  f"{tbl.names[at]} {b} {hi}", lvl+1, root)

def strategy(tree):            # {column: % of spread removed}
  out = {}
  for t in nodes(tree):
    if t.bin:
      s = tree.tbl.names[t.bin[0]]
      out[s] = out.get(s, 0) + 100*worth(t) / tree.here.spread()
  return dict(sorted(out.items(), key=lambda kv: -kv[1]))

# -- score the columns, for one row ------------------------------
def nodes(tree):
  yield tree
  if tree.bin: yield from nodes(tree.yes); yield from nodes(tree.no)

def bins(tree):                # from all splits seen, all nodes
  seen = {}
  for t in nodes(tree):
    for _,(at,lo,hi) in t.seen.values():
      seen.setdefault((at, lo == hi), set()).add(hi)
  for (at,sym),vs in seen.items():
    vs = list(vs) if sym else [-BIG, *sorted(vs), BIG]
    for lo,hi in zip(vs, vs if sym else vs[1:]): yield at, lo, hi

def steps(tree, row, k=None):  # {column: sum of its steps}
  guess, out = tree.here.mean(k), {}
  while tree.bin:
    at   = tree.bin[0]
    tree = tree.yes if has(tree.bin, row) else tree.no
    n    = tree.here.n
    step = (tree.here.mean(k) - guess) * n / (n + the.doubt)
    out[at] = out.get(at, 0) + step
    guess += step
  return out

def binScores(rows, y, bins):  # {bin: score}, for one class
  mu     = sum(map(y, rows)) / len(rows)
  error  = [y(r) - mu for r in rows]
  inside = {b: [n for n,r in enumerate(rows) if has(b, r)]
            for b in bins}
  scores = dict.fromkeys(inside, 0)
  for _ in range(the.rounds):
    for b,ns in inside.items():
      d = the.rate * sum(error[n] for n in ns) / (len(ns) + the.few)
      scores[b] += d
      for n in ns: error[n] -= d
  return scores

def gainGaps(tree, row, middle): # {column: gain * gap}
  return {at: gain * (1 if row[at] == "?" else
                      tree.tbl.cols[at].gap(row[at], middle[at]))
          for at,(gain,_) in tree.seen.items() if at in middle}

def top(tree, scores):         # just the largest scores
  keep = max(the.top, ceil(len(tree.tbl.x) / the.part))
  ats  = sorted(scores, key=lambda at: -abs(scores[at]))
  return {at: scores[at] for at in ats[:keep] if scores[at]}

# -- three tasks: tree first, then add, vote, or set ----------------
# why(row) = the scores kept. Answers come only from those.
def total(start, scores): return start + sum(scores.values())

def regressor(tbl, y):         # row -> start, scores
  tree = Tree(tbl, y, Num)
  return lambda row: (tree.here.mu, top(tree, steps(tree, row)))

def classifier(tbl, y):        # row -> {class: (start, scores)}
  tree   = Tree(tbl, y, Sym)
  bs     = list(bins(tree))
  scored = {k: binScores(tbl.rows, lambda r: y(r) == k, bs)
            for k in tree.here.has}
  def one(row, k, held):
    out = {at: v/2 for at,v in steps(tree, row, k).items()}
    for b in held: out[b[0]] = out.get(b[0], 0) + scored[k][b]
    return tree.here.mean(k), top(tree, out)
  def why(row):
    held = [b for b in bs if has(b, row)]
    return {k: one(row, k, held) for k in scored}
  return why

def optimizer(tbl, y):         # row -> {column: (score, new value)}
  tree = best = Tree(tbl, y, Num)
  while best.bin:
    best = min(best.yes, best.no, key=lambda t: t.here.mu)
  middle = {at: snap(tbl, at, best.tbl.cols[at].mid())
            for at in tree.seen if best.tbl.cols[at].n}
  def why(row):
    kept = top(tree, gainGaps(tree, row, middle))
    return {at: (kept[at], middle[at]) for at in kept}
  return why

def regress(tbl, y):           # row -> number
  why = regressor(tbl, y)
  return lambda row: total(*why(row))

def classify(tbl, y):          # row -> {class: total}
  why = classifier(tbl, y)
  return lambda row: {k: total(*why1) for k,why1 in why(row).items()}

def optimize(tbl, y):          # row -> better row
  why = optimizer(tbl, y)
  def plan(row):
    new = why(row)
    return [new[at][1] if at in new else v
            for at,v in enumerate(row)]
  return plan

def tactics(tbl, row, start, scores, scale=1): # print the sum
  v = start
  print(f"{'':>8} {scale*v:8.1f}  start: the average")
  for at,d in scores.items():
    v += d
    print(f"{scale*d:+8.1f} {scale*v:8.1f} ",
          f"{tbl.names[at]} = {row[at]}")

def snap(tbl, at, v):          # nearest value seen in column
  return min((r[at] for r in tbl.rows if r[at] != "?"),
             key=lambda u: tbl.cols[at].gap(u, v))

# -- main: run the command line ------------------------------------
def run(f, the, pre=""):
  print(pre, end=""); random.seed(the.seed)
  try: f(); return 0
  except Exception: traceback.print_exc(); return 1

def cli(the, g):               # g = globals() of the calling file
  d, todo, bad = vars(the), sys.argv[1:] or ["-h"], 0
  eg = {k[5:]: f for k,f in g.items() if k[:5] == "test_"}
  while todo:
    k = todo.pop(0).lstrip("-")
    if   k == "h"        : print(g["__doc__"]); about(eg)
    elif k == "all"      : todo = [*eg, *todo]
    elif k in eg         : bad += run(eg[k], the, f"\n# {k}\n")
    elif k in d and todo : d[k] = coerce(todo.pop(0))
    else                 : sys.exit(f"unknown {k} (try -h)")
  sys.exit(bad)

def about(eg):
  for k,f in eg.items(): print(f"  --{k:9} {f.__doc__}")

if __name__ == "__main__": cli(the, globals())
