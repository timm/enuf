#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# enuf : just enough to regress, classify, optimize, plan, and explain
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
import sys, random, os, math
from math import sqrt, ceil
from bisect import bisect_left, bisect_right
from types import SimpleNamespace as o
from collections import Counter

the = o(seed=1234567891, p=2, bins=5, start=4, budget=45, pool=256,
        check=5, testRatio=.5, voters=30, cuts=16, cap=200, rcap=1000,
        file="~/gits/moot/optimize/misc/auto93.csv")

def coerce(s):
  for f in [int, float]:
    try: return f(s)
    except ValueError: pass
  return {"True": True, "False": False}.get(s, s.strip())

def csv(f):
  with open(os.path.expanduser(f), encoding="utf-8") as fp:
    for line in fp:
      if line := line.strip(): yield [coerce(x) for x in line.split(",")]

def mean(xs): xs = list(xs); return sum(xs) / len(xs)
def shuffle(xs): xs = xs[:]; random.shuffle(xs); return xs

# -- Columns --------------------------------------------------------------
# `Num` is a (n, mu, m2) tuple, `Sym` a dict of countss. `welford` updates
# `Num`s incremnetally. `entropy` report diversity in a  dictionary.
Sym = dict
Num = lambda: (0, 0, 0)

def welford(num,v):
  n,mu,m2=num
  n += 1; d = v - mu; mu += d / n
  return n, mu, m2 + d * (v - mu)

def entropy(d):
  N = sum(d.values())
  return sum(n / N * math.log2(N / n) for n in d.values() if n > 0)

# -- Data -----------------------------------------------------------------
# `Tbl` rows + cols.  `add` updates any of them; `mid` and `div`
#  summarize; `trainTest` and `someRowsPerClass` split and cap rows.
def add(i, v):
  if v == "?": return i
  match i:
    case dict()      : i[v] = i.get(v, 0) + 1
    case (n, mu, m2) : return welford(i, v)
    case o(rows=_)   :
      i.rows += [v]
      i.cols.all = [add(c, x) for c, x in zip(i.cols.all, v)]
  return i

def adds(xs, i=None):
  i = Num() if i is None else i
  for x in xs: i = add(i, x)
  return i

def mid(i):
  match i:
    case (_, mu, _) : return mu
    case dict()     : return "?" if not i else max(i, key=i.get)
    case o(cols=_)  : return [mid(c) for c in i.cols.all]

def div(i):
  match i:
    case (n, _, m2) : return 0 if n < 2 else (m2 / (n - 1)) ** .5
    case dict()     : return entropy(i)
    case o(cols=_)  : return [div(c) for c in i.cols.all]

def Tbl(src):
  src = iter(src); names = next(src)
  i = o(rows=[], cols=o(names=names, all=[], x=[], y={}, klass=None))
  for at, s in enumerate(names):
    i.cols.all += [Num() if s[0].isupper() else Sym()]
    if s[-1] not in "+-!X": i.cols.x += [at]
    if s[-1] in "+-": i.cols.y[at] = s[-1] != "-" # 0,1 for (min,max)imize
    if s[-1] == "!": i.cols.klass = at
  for row in src: add(i, row)
  return i

def data(f=None): return Tbl(csv(f or the.file))
def clone(tbl, rows=[]): return Tbl([tbl.cols.names] + rows)

def trainTest(rows, n=.5):
  rows = shuffle(rows); cut = int(len(rows) * (1 - n))
  return rows[:cut], rows[cut:]

def someRowsPerClass(rows, n, key=lambda r: 0):
  seen, out = {}, []
  for r in shuffle(rows):
    k = key(r); seen[k] = seen.get(k, 0) + 1
    if seen[k] <= n: out += [r]
  return out

# -- Distance -------------------------------------------------------------
# `norm` squashes numbers to 0..1; `distx` is row-to-row distance over
# x columns (`dist1` per column), `disty` is a row's distance to the
# ideal y goals.
def norm(num, v):
  if v == "?": return v
  z = (v - mid(num)) / (div(num) + 1e-32)
  return 1 / (1 + math.exp(-1.7 * max(-3, min(3, z))))

def minkowski(xs):
  n, d = 0, 0
  for x in xs: n += 1; d += x ** the.p
  return (d / n) ** (1 / the.p)

def disty(tbl, row):
  return minkowski(abs(norm(tbl.cols.all[at], row[at]) - goal)
                   for at, goal in tbl.cols.y.items())

def distx(tbl, r1, r2):
  return minkowski(dist1(tbl.cols.all[at], r1[at], r2[at])
                   for at in tbl.cols.x)

def dist1(col, a, b):
  if a == b == "?": return 1
  if type(col) is dict: return a != b
  a, b = norm(col, a), norm(col, b)
  a = a if a != "?" else (0 if b > .5 else 1)
  b = b if b != "?" else (0 if a > .5 else 1)
  return abs(a - b)

# -- Bins, scores ---------------------------------------------------------
# `borders` finds quantile cuts and `bin` maps a value into them; `win`
# scores a row 0..100 (best row = 100); `yOfNearestX` predicts
# `disty` from the nearest labeled row.
def borders(col, xs, n):
  xs = [] if type(col) is dict else sorted(x for x in xs if x != "?")
  m = len(xs)
  return list(dict.fromkeys(xs[j * m // n] for j in range(n) if m))

def bin(bs, x):
  return x if (x == "?" or not bs) else bs[max(0, bisect_right(bs, x) - 1)]

def win(tbl):
  ys = [disty(tbl, r) for r in tbl.rows]; lo, mu = min(ys), mean(ys)
  return lambda r: round(100 * (mu - disty(tbl, r)) / (mu - lo + 1e-32))

def yOfNearestX(tbl, rows=None):
  rows = rows or tbl.rows
  return lambda r: disty(tbl, min(rows, key=lambda s: distx(tbl,r,s)))

# -- Binned rows ----------------------------------------------------------
# `binned` labels each x value by its bin (16 quantiles, commonest
# 15 symbols) and gives each column a scale; `distb` is `distx` over
# those labels (`dist1b` per column). `distb` is a speed special case,
# not a new idea: profiling shows `norm` (its exp) is the hotspot, so
# rows are binned once and the trees' many compares skip it (same
# accuracy as `distx`, ~35% faster). Columns (and weights) are passed
# in, so trees can use sqrt(|x|) of them. One difference: two "?"s
# are 0 apart here (no evidence), 1 apart in `dist1`.
MISSING = -1   # bin label for "?" (all real labels are >= 0)

def binned(tbl):
  n, cols = the.cuts, {at: tbl.cols.all[at] for at in tbl.cols.x}
  def labels(at, c):
    if type(c) is dict:
      return sorted(c, key=lambda v: (-c[v], str(v)))[:n - 1]
    return borders(c, [r[at] for r in tbl.rows], n)
  def label(c, b, v):
    if v == "?": return MISSING
    if type(c) is dict: return b.index(v) if v in b else len(b)
    return max(0, bisect_right(b, v) - 1)
  cut = {at: labels(at, c) for at, c in cols.items()}
  # symbol labels are ranks, so their order means nothing: scale 1 makes
  # any mismatch hit `dist1b`'s cap of 1, i.e. 0/1 Hamming distance.
  # Numbers scale by the bins they got, not the `n` asked for: `borders`
  # drops repeats, so a column of few distinct values keeps few bins and
  # 1/(n-1) would shrink its whole range (a 0/1 Num would move 1/15 as
  # far as the same column held as a Sym; a constant one, not at all).
  z = {at: 1 if type(c) is dict else 1 / max(1, len(cut[at]) - 1)
       for at, c in cols.items()}
  return z, lambda r: {at: label(cols[at], b, r[at])
                       for at, b in cut.items()}

def dist1b(s, a, b):
  if a == b == MISSING: return 0              # both unknown: no evidence
  if a == MISSING or b == MISSING: return 1   # one unknown: far
  return min(1, abs(a - b) * s)

def distb(cols):
  return lambda u, v: minkowski(dist1b(s, u[at], v[at]) for at, s in cols)

# -- Index trees ----------------------------------------------------------
# `indexTree` splits rows on distance to a random pole, at the
# median, until stop rows remain; `some` builds `the.voters` such
# trees, each on half the rows and sqrt(|x|) columns.
def byRandom(at): return random.random()
def byWeights(w): return lambda at: random.random() ** (1 / w[at])

def someCols(cols, key=byRandom):
  return sorted(cols, key=key)[-ceil(sqrt(len(cols))):]

def indexTree(binnedRows, dist, stop, leaf):
  pole = random.choice(binnedRows)[0]
  d = lambda it: dist(pole, it[0])
  rows = sorted(binnedRows, key=d); cut = d(rows[len(rows) // 2])
  if len(rows) <= stop or cut == d(rows[0]): return leaf(rows)
  i = bisect_left(rows, cut, key=d)
  return (pole, cut, indexTree(rows[:i], dist, stop, leaf),
                     indexTree(rows[i:], dist, stop, leaf))

def some(z, binnedRows, stop, leaf, key=byRandom):
  def view():
    dist = distb([(at, z[at]) for at in someCols(z, key)])
    half = random.sample(binnedRows, max(1, len(binnedRows) // 2))
    return dist, indexTree(half, dist, stop, leaf)
  views = [view() for _ in range(the.voters)]
  def leaves(u):
    for dist, node in views:
      while type(node) is tuple:
        node = node[2] if dist(node[0], u) < node[1] else node[3]
      yield node
  return leaves

# -- Learners -------------------------------------------------------------
# nn(30): `classify` sums 30 leaves' class shares; `regress` averages
# the y of each leaf's nearest row, with columns weighted by
# `correlationRatio`. `capAndBin` caps and bins the training rows.
def capAndBin(tbl, y, rows, n, key=lambda r: 0):
  rows = someRowsPerClass([r for r in rows if y(r) != "?"], n, key)
  z, bins = binned(tbl)
  return z, bins, [(bins(r), y(r)) for r in rows]

def correlationRatio(binnedRows, at):
  g = {}
  for u, y in binnedRows: g[u[at]] = add(g.get(u[at], Num()), y)
  return max(0, 1 - sum(m2 for _, _, m2 in g.values())
                    / (adds(y for _, y in binnedRows)[2] + 1e-32))

def regress(tbl, y, rows=None):
  z, bins, binnedRows = capAndBin(tbl, y, rows or tbl.rows, the.rcap)
  w = {c: correlationRatio(binnedRows, c) + 1e-3 for c in z}
  top = max(w.values())
  near = distb([(c, z[c] * sqrt(w[c] / top)) for c in z])
  few = lambda its: random.sample(its, min(16, len(its)))
  ensemble = some(z, binnedRows, 16, few, byWeights(w))
  def guess(row):
    u = bins(row)
    return mean(min(leaf, key=lambda it: near(it[0], u))[1]
                for leaf in ensemble(u))
  return guess

def classify(tbl, y=None, rows=None):
  y = y or (lambda r: r[tbl.cols.klass])
  z, bins, binnedRows = capAndBin(tbl, y, rows or tbl.rows, the.cap, y)
  share = lambda its: {k: n / len(its)
                       for k, n in Counter(k for _, k in its).items()}
  ensemble = some(z, binnedRows, 4, share)
  def guess(row):
    votes = {}
    for leaf in ensemble(bins(row)):
      for k, v in leaf.items(): votes[k] = votes.get(k, 0) + v
    return max(votes, key=votes.get)
  return guess


# -- Acquire --------------------------------------------------------------
# `acquire` labels `the.start` rows, then, until `the.budget`, labels
# the pool row that `moreBestThanRest` scores as nearest the best
# rows' centroid and furthest from the rest's.
def moreBestThanRest(lab, best, rest):
  b, r = mid(best), mid(rest)
  return lambda x: distx(lab, x, r) - distx(lab, x, b)

def acquire(tbl, rows=None, score=moreBestThanRest):
  rows      = shuffle(rows or tbl.rows)
  lab, pool = rows[:the.start], rows[the.start:][:the.pool]
  def ranked():
    t = clone(tbl, lab); lab.sort(key=lambda r: disty(t, r)); return t
  while pool and len(lab) < the.budget:
    t = ranked()
    n = int(sqrt(len(lab)))
    pool.sort(key=score(t, clone(tbl, lab[:n]), clone(tbl, lab[n:])))
    lab += [pool.pop()]
  ranked()
  return lab

# -- Planner --------------------------------------------------------------
# `planner` returns a function that changes `k` fields in a row.
# Data is divided into sqrt(n) `best` and the remaining `rest`.
# The bins of a row in a group gain points, normalized by group size,
# incremented by the delta (mean y of other group) - y(row). For rows
# in best, this adds gains; for rows in rest, it subtracts.
def gains(best, rest, y, xbins):
  W = {}
  def vote(us, them):
    mu = mean(map(y, them))
    for r in us:
      w = (mu - y(r)) / len(us)
      for at in xbins:
        if r[at] != "?":
          k = (at, bin(xbins[at], r[at]))
          W[k] = W.get(k, 0) + w
  vote(best, rest)         # best rows add to the bins they hold
  vote(rest, best)         # rest rows subtract from theirs
  return sorted(((s, *k) for k, s in W.items() if s > 0), reverse=True)

def planner(tbl, lab=None):
  lab = lab or tbl.rows
  t = clone(tbl, lab); y = lambda r: disty(t, r)
  lab = sorted(lab, key=y); n = int(sqrt(len(lab)))
  xbins = {at: borders(t.cols.all[at], [r[at] for r in lab], the.bins)
           for at in t.cols.x}
  rules = gains(lab[:n], lab[n:], y, xbins)
  def plan(row, k):
    new, done = row[:], set()
    for _, at, v in rules:
      if len(done) == k: break
      if at in done: continue
      done.add(at)
      if bin(xbins[at], new[at]) != v: new[at] = v
    return new
  return rules, plan

# -- Tests ----------------------------------------------------------------
# `validate`: `acquire` on train, check `the.check` test rows the
# model ranks best. `test_x` runs from the command line as -x.
def validate(tbl, model=yOfNearestX):
  train, test = trainTest(tbl.rows, the.testRatio)
  lab = clone(tbl, acquire(tbl, train))
  top = sorted(test, key=model(lab))[:the.check]
  lab = clone(tbl, lab.rows + top)
  return min(top, key=lambda r: disty(lab, r))

def test_the(): print(the)

def test_tbl():
  t = data()
  print(len(t.rows), "rows;", len(t.cols.x), "x;", len(t.cols.y), "y")
  print([x if type(x) is str else round(x, 2) for x in mid(t)])
  num = adds([1, 2, 3, 4, 5])
  assert mid(num) == 3 and abs(div(num) - 1.58) < .01
  assert mid(adds("aaabbc", Sym())) == "a"

def test_dist():
  t = data(); r = t.rows[0]
  near = sorted(t.rows, key=lambda s: distx(t, r, s))
  assert distx(t, r, r) == 0 and near[0] is r
  assert all(0 <= distx(t, r, s) <= 1 for s in t.rows)
  assert all(0 <= disty(t, s) <= 1 for s in t.rows)
  for s in near[:3] + near[-3:]: print(round(distx(t, r, s), 2), s)

def test_classify():
  for f in ["iris", "diabetes", "soybean"]:
    t = data(f"~/gits/moot/classify/{f}.csv"); at = t.cols.klass
    train, test = trainTest(t.rows, the.testRatio)
    f1 = classify(t, rows=train)
    one = lambda r: min(train, key=lambda q: distx(t, r, q))[at]
    s = mean(f1(r) == r[at] for r in test)
    n = mean(one(r) == r[at] for r in test)
    print(f"some {s:.2f}  one {n:.2f}  {f}")

def test_regress():
  for f in ["misc/auto93", "config/SS-M", "process/pom3a"]:
    t = data(f"~/gits/moot/optimize/{f}.csv")
    t = clone(t, shuffle(t.rows)[:1000]); y = lambda r: disty(t, r)
    train, test = trainTest(t.rows, the.testRatio)
    mu = mean(map(y, train))
    err = lambda g: (mean(abs(g(r) - y(r)) for r in test)
                     / mean(abs(mu - y(r)) for r in test))
    s = err(regress(t, y, train))
    n = err(lambda r: y(min(train, key=lambda q: distx(t, r, q))))
    print(f"some {s:.2f}  one {n:.2f}  (mean = 1.00)  {f}")
    assert s < 1

def test_acquire():
  t = data(); w = win(t); n = the.budget + the.check
  ours = sorted(w(validate(t)) for _ in range(20))
  rand = sorted(w(max(random.sample(t.rows, n), key=w)) for _ in range(20))
  print(f"win: validate {ours[10]}, random {rand[10]}  ({n} labels)")
  assert len(acquire(t)) == the.budget

# `test_planner`: acquire labels from train, build the planner from
# them, apply its plans with the 4/8 rule, and score 100 test rows
# before and after by the true d2h of their nearest 128 held-out
# neighbours (fig5's acq:notbad2). No args: one fold, printing rules
# and gain. With (t, (train, test)): silent, returning the win gains.
# `test_planners` aggregates those over a 5x2 cross-val, printing the
# data set's mean win gain as a rounded percent.
def test_planner(t=None, fold=None):
  inPlanners = t is not None
  if not inPlanners: t = data(); fold = trainTest(t.rows, the.testRatio)
  train, test = fold
  k = 4 if len(t.cols.x) <= 11 else 8
  ys = [disty(t, r) for r in t.rows]; mu, lo = mean(ys), min(ys)
  rules, plan = planner(t, acquire(t, train))
  gains = []
  for r in someRowsPerClass(test, 100):
    ref = yOfNearestX(t, someRowsPerClass(
            [s for s in test if s is not r], 128))
    gains += [(ref(r) - ref(plan(r, k))) / (mu - lo + 1e-32)]
  if inPlanners: return gains
  for s, at, v in rules[:6]: print(f"{s:8.2f} {t.cols.names[at]} = {v}")
  print(f"win gain {mean(gains):.2f}")

def test_planners():
  t = data(); gains = []
  for _ in range(5):
    a, b = trainTest(t.rows, .5)
    gains += test_planner(t, (a, b)) + test_planner(t, (b, a))
  print(round(100 * mean(gains)))

# -- Main -----------------------------------------------------------------
# `cli`: -x runs `test_x`, -key value sets `the.key`; `test_all` runs all.
def test_all():
  for k, fn in list(globals().items()):
    if k.startswith("test_") and k != "test_all":
      print("\n#", k); random.seed(the.seed); fn()

def cli(args):
  while args:
    random.seed(the.seed)
    k = args.pop(0).lstrip("-")
    if fn := globals().get("test_" + k): fn()
    elif k in vars(the): setattr(the, k, coerce(args.pop(0)))
    else: print("unknown?", k)

if __name__ == "__main__": cli(sys.argv[1:])
