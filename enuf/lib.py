#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
# lib : tricks that know nothing about tables or settings
# (c) 2027 Tim Menzies <timm@ieee.org>, MIT license
import glob, multiprocessing, os, random, re, sys, types
BIG = 1E32

# -- Files ----------------------------------------------------------------
def coerce(s):
  "String to int, float or bool, if it looks like one; else stripped."
  for f in [int, float]:
    try: return f(s)
    except ValueError: pass
  return {"True": True, "False": False}.get(s, s.strip())

def settings(doc):
  "Settings, from the '  -key  text = default' lines of a help string."
  return types.SimpleNamespace(**{k: coerce(v) for k, v in
           re.findall(r"\n  -(\w+)[^=\n]*=\s*(\S+)", doc)})

def cli(the, g):
  "-x runs eg_x() (-all: each, bar moot); -key value sets the.key; -h."
  egs = {k[3:]: f for k, f in g.items() if k.startswith("eg_")}
  args = sys.argv[1:] or ["-h"]
  while args:
    k = args.pop(0).lstrip("-")
    if k == "h":
      print((g.get("__doc__") or "").strip())
      for name, f in egs.items(): print(f"  -{name:9}{f.__doc__ or ''}")
    elif k == "all":
      for name, f in egs.items():
        if name != "moot": print("\n# " + name); f()   # moot is slow
    elif f := egs.get(k): f()
    elif type(v := vars(the).get(k)) is bool: setattr(the, k, not v)
    elif k in vars(the) and args: setattr(the, k, coerce(args.pop(0)))
    else: sys.exit(f"unknown -{k} (try -h)")

def csv(f):
  "Yield each non-blank line of file f as a list of coerced cells."
  with open(os.path.expanduser(f), encoding="utf-8") as fp:
    for line in fp:
      if line := line.strip(): yield [coerce(x) for x in line.split(",")]

# -- Lists ----------------------------------------------------------------
def le(x, y):
  "True if x <= y; pass as `lt` to make `bisect` find the rightmost place."
  return x <= y

def bisect(a, x, key=lambda z: z, lt=lambda x, y: x < y):
  "Leftmost place in sorted `a` to insert x (rightmost, if lt=le)."
  lo, hi = 0, len(a)
  while lo < hi:
    mid = (lo + hi) // 2
    lo, hi = (mid + 1, hi) if lt(key(a[mid]), x) else (lo, mid)
  return lo

def shuffle(xs):
  "A shuffled copy of xs; xs itself is left alone."
  xs = xs[:]; random.shuffle(xs); return xs

def xval(rows, repeats=20):
  "Yield shuffled (train, test) halves of rows, `repeats` times."
  for seed in range(repeats):
    random.seed(seed)
    rows = shuffle(rows); n = len(rows) // 2
    yield rows[:n], rows[n:]

def discretize(lst, bins=5):
  "(lo, hi) for up to `bins` equal-frequency bins, -BIG to BIG; skips '?'."
  lst = sorted(v for v in lst if v != "?")
  cuts = sorted(set(lst[::max(1, len(lst) // bins)][:bins]))[1:]
  return list(zip([-BIG] + cuts, cuts + [BIG]))

def many(fn, dir, jobs=8):
  "Print, sorted, fn(file) of each csv under dir; `jobs` files at a time."
  files = glob.glob(os.path.expanduser(dir) + "/**/*.csv", recursive=True)
  out = []
  with multiprocessing.get_context("fork").Pool(jobs) as pool:
    for x in pool.imap_unordered(fn, files):
      out += [] if x is None else [x]         # None: fn skipped that file
      print(".", file=sys.stderr, end="", flush=True)
  print(file=sys.stderr); out.sort()
  for i in range(0, len(out), 10):
    print(*[f"{x:4}" for x in out[i:i+10]], sep="")
  print("\n  n", len(out),
        *[f"q{p} {out[len(out) * p // 100]}" for p in (10, 25, 50, 75)])
  return out

# -- Tests ----------------------------------------------------------------
EG = "~/gits/moot/optimize/misc/auto93.csv"      # a small example file

def eg_coerce():
  "Strings become int, float or bool; anything else is stripped."
  got = [coerce(s) for s in ["1", "2.5", "True", " a "]]
  assert got == [1, 2.5, True, "a"]

def eg_csv():
  "Print the first rows of a csv file; numbers arrive as numbers."
  rows = list(csv(EG))
  for row in rows[:3]: print(" ", row)
  assert len(rows) == 399 and type(rows[1][0]) is int

def eg_xval():
  "Each split is two halves that, together, hold every row once."
  xs = list(range(21))
  for train, test in xval(xs, 5):
    assert len(train) == 10 and sorted(train + test) == xs

def eg_cuts():
  "Bins run from -BIG to BIG; each starts where the last one ended."
  bins = discretize(list(range(100)) + ["?"], 4)
  print(" ", bins)
  assert len(bins) == 4 and bins[0][0] == -BIG and bins[-1][1] == BIG
  assert all(a[1] == b[0] for a, b in zip(bins, bins[1:]))

def eg_bisect():
  "Finds the leftmost place; or the rightmost, when told lt=le."
  a = [1, 3, 3, 3, 7]
  assert [bisect(a, x) for x in [0, 3, 5, 9]] == [0, 1, 4, 5]
  assert bisect(a, 3, lt=le) == 4

if __name__ == "__main__": cli(types.SimpleNamespace(), globals())
