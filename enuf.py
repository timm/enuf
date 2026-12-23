#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# enuf : just enough to regress, classify, optimize, plan, and explain
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
import sys, random, os, math, glob, multiprocessing
from math import sqrt, ceil
from bisect import bisect_left, bisect_right
from types import SimpleNamespace as o
from collections import Counter

the = o(seed=1234567891, p=2, bins=5, start=4, budget=45, pool=256,
        check=5, testRatio=.5, voters=30, cuts=16, cap=200, rcap=1000,
        repeats=20, top=4, label=45, test=1000, rows=1000,
        cliff=.195, conf=1.36, jobs=8,
        dir="~/gits/moot/optimize",
        file="~/gits/moot/optimize/misc/auto93.csv")

BIG = 1E32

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

def le(x, y): return x <= y

def bisect(a, x, key=lambda z: z, lt=lambda x, y: x < y):
  # leftmost place in sorted `a` to insert x (rightmost, if lt=le)
  lo, hi = 0, len(a)
  while lo < hi:
    mid = (lo + hi) // 2
    lo, hi = (mid + 1, hi) if lt(key(a[mid]), x) else (lo, mid)
  return lo

def xval(rows, repeats=20):
  # shuffled (train, test) halves, `repeats` times; reseeds per split
  for seed in range(repeats):
    random.seed(seed)
    rows = shuffle(rows); n = len(rows) // 2
    yield rows[:n], rows[n:]

def discretize(lst, bins=5):
  # (lo, hi) for up to `bins` equal-frequency bins, -BIG..BIG; skips "?"
  lst = sorted(v for v in lst if v != "?")
  cuts = sorted(set(lst[::max(1, len(lst) // bins)][:bins]))[1:]
  return list(zip([-BIG] + cuts, cuts + [BIG]))

def many(fn, dir, jobs=8):
  # print, sorted, fn(file) of each csv under dir; `jobs` at a time
  files = glob.glob(os.path.expanduser(dir) + "/**/*.csv", recursive=True)
  out = []
  with multiprocessing.get_context("fork").Pool(jobs) as pool:
    for x in pool.imap_unordered(fn, files):
      out += [] if x is None else [x]       # None: fn skipped that file
      print(".", file=sys.stderr, end="", flush=True)
  print(file=sys.stderr); out.sort()
  for i in range(0, len(out), 10):
    print(*[f"{x:4}" for x in out[i:i+10]], sep="")
  print("\n  n", len(out),
        *[f"q{p} {out[len(out) * p // 100]}" for p in (10, 25, 50, 75)])
  return out

# -- Columns --------------------------------------------------------------
# `Num` is a (n, mu, m2) tuple, `Sym` a dict of counts. `welford` updates
# a Num with one more value; `mid` and `div` are a column's middle and
# diversity.
Sym = dict
Num = lambda: (0, 0, 0)

def welford(num, v):
  n, mu, m2 = num
  n += 1; d = v - mu; mu += d / n
  return n, mu, m2 + d * (v - mu)

def entropy(d):
  n = sum(d.values())
  return -sum(v / n * math.log(v / n, 2) for v in d.values() if v > 0)

# -- Data -----------------------------------------------------------------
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
    case dict()     : return max(i, key=i.get)
    case (_, mu, _) : return mu
    case o(cols=_)  : return [mid(c) for c in i.cols.all]

def div(i):
  match i:
    case dict()      : return entropy(i)
    case (n, _, m2)  : return 0 if n < 2 else (m2 / (n - 1)) ** .5
    case o(cols=_)   : return [div(c) for c in i.cols.all]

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

perClass = someRowsPerClass

# -- X bins ---------------------------------------------------------------
# `xbins` yields (at, lo, hi) for every bin of every x column, from the
# x values alone (no labels used); `within` tests membership.
def xbins(tbl, bins=5):
  for at in tbl.cols.x:
    col = tbl.cols.all[at]
    if type(col) is Sym:
      for x in col:
        yield at, x, x
    else:
      for lo, hi in discretize((r[at] for r in tbl.rows), bins):
        yield at, lo, hi

def within(x, lo, hi):
  if x == "?": return False
  return x == lo if lo == hi else lo <= x < hi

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
  return lambda r: 100 * (mu - disty(tbl, r)) / (mu - lo + 1e-32)

def yOfNearestX(tbl, rows=None):
  rows = rows or tbl.rows
  return lambda r: disty(tbl, min(rows, key=lambda s: distx(tbl, r, s)))

# -- Binned rows ----------------------------------------------------------
# `binned` labels each x value by its `xbins` bin and gives each column
# a scale; `distb` is `distx` over those labels. A speed special case,
# not a new idea: profiling shows `norm` (its exp) is the hotspot, so
# rows are binned once and the trees' many compares skip it.
MISSING = -1   # bin label for "?" (all real labels are >= 0)

def binned(tbl, rows, y, cuts=16):
  all = {at: [] for at in tbl.cols.x}
  for at, lo, hi in xbins(tbl, cuts): all[at] += [(lo, hi)]
  def label(at, v):                # which of this column's bins holds v?
    return next((i for i, (lo, hi) in enumerate(all[at])
                 if within(v, lo, hi)), MISSING)
  z = {at: 1 if type(tbl.cols.all[at]) is Sym else 1 / (cuts - 1)
       for at in all}
  bins = lambda r: {at: label(at, r[at]) for at in all}
  return z, bins, [(bins(r), y(r)) for r in rows if y(r) != "?"]

def distb(cols):
  def gap(s, a, b):
    if a == b: return 0                       # same bin; both unknown
    if a == MISSING or b == MISSING: return 1 # one unknown: far
    return min(1, abs(a - b) * s)
  return lambda u, v: minkowski(gap(s, u[at], v[at]) for at, s in cols)

# -- Trees ----------------------------------------------------------------
# `tree` splits at the median distance to a random pole, till `stop`
# rows are left; `forest` grows `voters` such trees, each on half the
# rows and sqrt(|x|) columns (favoring w, when given).
def tree(its, dist, stop, leaf):
  pole = random.choice(its)[0]
  ds = [(dist(pole, it[0]), it) for it in its]
  cut = sorted(d for d, _ in ds)[len(ds) // 2]
  near = [it for d, it in ds if d < cut]
  if len(its) <= stop or not near: return leaf(its)
  far = [it for d, it in ds if d >= cut]
  return o(pole=pole, cut=cut, near=tree(near, dist, stop, leaf),
                               far=tree(far, dist, stop, leaf))

def forest(z, its, stop, leaf, w=None, voters=30):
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

# -- Learners -------------------------------------------------------------
# `classify` returns a row's class votes, summed over the leaves it
# reaches; `regress` averages the y of each leaf's nearest row, with
# columns weighted by `weight` (the correlation ratio).
def classify(tbl, rows=None, y=None, cap=None, cuts=None, voters=None):
  y = y or (lambda r: r[tbl.cols.klass])
  rows = perClass(rows or tbl.rows, cap or the.cap, y)
  z, bins, its = binned(tbl, rows, y, cuts or the.cuts)
  share = lambda its: {k: n / len(its) for k, n in
                       adds((k for _, k in its), Sym()).items()}
  leaves = forest(z, its, 4, share, voters=voters or the.voters)
  def votes(row):
    out = {}
    for leaf in leaves(bins(row)):
      for k, v in leaf.items(): out[k] = out.get(k, 0) + v
    return out
  return votes

def weight(its, at):
  g = {}
  for u, y in its: g[u[at]] = add(g.get(u[at], Num()), y)
  return max(0, 1 - sum(m2 for _, _, m2 in g.values())
                    / (adds(y for _, y in its)[2] + 1e-32))

def regress(tbl, y, rows=None, cap=None, cuts=None, voters=None):
  rows = perClass(rows or tbl.rows, cap or the.rcap)
  z, bins, its = binned(tbl, rows, y, cuts or the.cuts)
  w = {at: weight(its, at) + 1e-3 for at in z}; top = max(w.values())
  near = distb([(at, z[at] * sqrt(w[at] / top)) for at in z])
  few = lambda its: random.sample(its, min(16, len(its)))
  leaves = forest(z, its, 16, few, w, voters or the.voters)
  def guess(row):
    u = bins(row)
    return mean(min(leaf, key=lambda it: near(it[0], u))[1]
                for leaf in leaves(u))
  return guess

# -- Stats ----------------------------------------------------------------
# `same`: two lists of numbers are too alike to tell apart (Cliff's
# delta and Kolmogorov-Smirnov); `rank` scores many lists; `auc` is
# the chance a wanted item outscores an unwanted one.
def cliffs(xs, ys):
  d = sum(bisect(ys, x) - (len(ys) - bisect(ys, x, lt=le)) for x in xs)
  return abs(d) / (len(xs) * len(ys))

def ks(xs, ys):
  n, m = len(xs), len(ys)
  d = max(abs(bisect(xs, v, lt=le) / n - bisect(ys, v, lt=le) / m)
          for v in xs + ys)
  return d / ((n + m) / (n * m)) ** .5

def same(xs, ys, cliff=None, conf=None):
  xs, ys = sorted(xs), sorted(ys)
  return (cliffs(xs, ys) <= (cliff or the.cliff) or
          ks(xs, ys) <= (conf or the.conf))

def rank(d, cliff=None, conf=None):
  out, pool, r = {}, [], 1
  m = lambda kv: sorted(kv[1])[len(kv[1]) // 2]
  for k, xs in sorted(d.items(), key=m):
    if pool and not same(pool, xs, cliff, conf): r, pool = r + 1, []
    pool = pool + list(xs); out[k] = r
  return out

def auc(pairs):
  yes = [s for s, w in pairs if w]
  no = sorted(s for s, w in pairs if not w)
  n = sum(bisect(no, s) + bisect(no, s, lt=le) for s in yes) # ties: half
  return n / (2 * len(yes) * len(no) + 1e-32)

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
def gains(best, rest, y, xb):
  W = {}
  def vote(us, them):
    mu = mean(map(y, them))
    for r in us:
      w = (mu - y(r)) / len(us)
      for at in xb:
        if r[at] != "?":
          k = (at, bin(xb[at], r[at]))
          W[k] = W.get(k, 0) + w
  vote(best, rest)         # best rows add to the bins they hold
  vote(rest, best)         # rest rows subtract from theirs
  return sorted(((s, *k) for k, s in W.items() if s > 0), reverse=True)

def planner(tbl, lab=None):
  lab = lab or tbl.rows
  t = clone(tbl, lab); y = lambda r: disty(t, r)
  lab = sorted(lab, key=y); n = int(sqrt(len(lab)))
  xb = {at: borders(t.cols.all[at], [r[at] for r in lab], the.bins)
        for at in t.cols.x}
  rules = gains(lab[:n], lab[n:], y, xb)
  def plan(row, k):
    new, done = row[:], set()
    for _, at, v in rules:
      if len(done) == k: break
      if at in done: continue
      done.add(at)
      if bin(xb[at], new[at]) != v: new[at] = v
    return new
  return rules, plan

# -- Plan (bins) ----------------------------------------------------------
# Label a few random rows, find the few x ranges where good rows live,
# use those to pick the best of the rest. `bestBins` keeps `the.top`
# bins whose rows fall furthest below the mean d2h; `validate` models
# from `the.label` train labels, then labels the `the.check` test rows
# the model ranks top and returns the best of them.
def bestBins(bins, tbl, top=4):
  bins = {k: 0 for k in bins}
  ds = [(disty(tbl, r), r) for r in tbl.rows]
  mu = mean(d for d, _ in ds)
  for d, row in ds:
    for at, lo, hi in bins:
      if within(row[at], lo, hi):
        bins[(at, lo, hi)] += d - mu
  return sorted(bins.items(), key=lambda z: z[1])[:top]

def scoreBins(bins, row):
  # sum of the scores of the bins that row is in; lower is better
  return sum(w for (at, lo, hi), w in bins if within(row[at], lo, hi))

def validate(tbl, train, test, maker, score, label=45, check=5):
  lab = clone(tbl, train[:label])          # all we know about y, so far
  model = maker(lab)
  top = sorted(test, key=lambda r: score(model, r))[:check]  # x only
  lab = clone(tbl, lab.rows + top)         # label those few as well
  return model, min(top, key=lambda r: disty(lab, r))

def showBins(tbl, bins):
  for (at, lo, hi), w in bins:
    what = lo if lo == hi else f"{lo} .. {hi}"
    print(f"  {w:6.2f}  {tbl.cols.names[at]:>10} : {what}")

def wins(file, repeats=20):
  # bin once; learn on each split; return table, last bins, sorted wins
  tbl = Tbl(csv(file))
  all = list(xbins(tbl, bins=the.bins))  # x values only: no labels used
  w = win(tbl)                           # the oracle: sees every y
  maker = lambda lab: bestBins(all, lab, top=the.top)
  out, bins = [], None
  for train, test in xval(tbl.rows, repeats):
    bins, best = validate(tbl, train, test, maker, scoreBins,
                          label=the.label, check=the.check)
    out += [round(w(best))]
  return tbl, bins, sorted(out)

def _plan(file):
  ws = wins(file, the.repeats)[2]
  return ws[len(ws) // 2]

# -- Tests ----------------------------------------------------------------
# `test_x` runs from the command line as -x.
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

def test_stats():
  g = lambda mu: [random.gauss(mu, 1) for _ in range(50)]
  d = dict(a=g(10), b=g(10.1), c=g(15), d=g(20))
  print(" ", ranks := rank(d))
  assert ranks == dict(a=1, b=1, c=2, d=3)

def test_classify():
  for f in ["iris", "diabetes", "soybean"]:
    t = data(f"~/gits/moot/classify/{f}.csv"); at = t.cols.klass
    train, test = trainTest(t.rows, the.testRatio)
    votes = classify(t, rows=train)
    f1 = lambda r: max(v, key=v.get) if (v := votes(r)) else "?"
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
  def grab():
    train, test = trainTest(t.rows, the.testRatio)
    lab = clone(t, acquire(t, train))
    top = sorted(test, key=yOfNearestX(lab))[:the.check]
    lab = clone(t, lab.rows + top)
    return min(top, key=lambda r: disty(lab, r))
  ours = sorted(w(grab()) for _ in range(20))
  rand = sorted(w(max(random.sample(t.rows, n), key=w)) for _ in range(20))
  print(f"win: validate {round(ours[10])}, random {round(rand[10])}"
        f"  ({n} labels)")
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
  gs = []
  for r in someRowsPerClass(test, 100):
    ref = yOfNearestX(t, someRowsPerClass(
            [s for s in test if s is not r], 128))
    gs += [(ref(r) - ref(plan(r, k))) / (mu - lo + 1e-32)]
  if inPlanners: return gs
  for s, at, v in rules[:6]: print(f"{s:8.2f} {t.cols.names[at]} = {v}")
  print(f"win gain {mean(gs):.2f}")

def test_planners():
  t = data(); gs = []
  for _ in range(5):
    a, b = trainTest(t.rows, .5)
    gs += test_planner(t, (a, b)) + test_planner(t, (b, a))
  print(round(100 * mean(gs)))

def test_plan():
  # the last bins learned, all the wins, and their median
  tbl, bins, ws = wins(the.file, the.repeats)
  showBins(tbl, bins)
  print("  wins", *ws)
  print("  win", ws[len(ws) // 2])

def test_moot():
  # median plan win of every csv under the.dir, the.jobs at a time
  ws = many(_plan, os.path.expanduser(the.dir), the.jobs)
  assert ws[len(ws) // 2] > 50

# -- Main -----------------------------------------------------------------
# `cli`: -x runs `test_x`, -key value sets `the.key`; `test_all` runs all.
def test_all():
  for k, fn in list(globals().items()):
    if k.startswith("test_") and k not in ("test_all", "test_moot"):
      print("\n#", k); random.seed(the.seed); fn()

def cli(args):
  while args:
    random.seed(the.seed)
    k = args.pop(0).lstrip("-")
    if fn := globals().get("test_" + k): fn()
    elif k in vars(the): setattr(the, k, coerce(args.pop(0)))
    else: print("unknown?", k)

if __name__ == "__main__": cli(sys.argv[1:])
