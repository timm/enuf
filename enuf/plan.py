#!/usr/bin/env -S python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=75 :
"""
plan : label a few random rows, find the few x ranges where good rows
       live, use those ranges to pick the best of the rest.
(c) 2027 Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 -m enuf.plan [OPTIONS] [COMMANDS]      (read left to right)

OPTIONS:
  -file    csv data  = ~/gits/moot/optimize/misc/auto93.csv
  -repeats train:test splits       = 5
  -bins    bins per numeric column = 5
  -top     bins in a model         = 4
  -label   train rows to label     = 45
  -check   test rows to label      = 5
  -dir     many csv files, for -moot = ~/gits/moot/optimize
  -jobs    processes, for -moot    = 8

COMMANDS:"""
from .data import disty, mean, Tbl, validate, win, within, xbins
from .lib import cli, csv, many, settings, xval

the = settings(__doc__)

# -- Learn ----------------------------------------------------------------
def bestBins(bins, tbl, top=4):
  "The `top` of `bins` whose rows fall furthest below the mean d2h."
  bins = {k: 0 for k in bins}
  ds = [(disty(tbl, r), r) for r in tbl.rows]
  mu = mean(d for d,_ in ds)
  for d,row in ds:
    for at,lo,hi in bins:
      if within(row[at], lo, hi):
        bins[(at,lo,hi)] += d - mu
  return sorted(bins.items(), key=lambda z: z[1])[:top]

def score(bins, row):
  "Sum of the scores of the bins that row is in; lower is better."
  return sum(w for (at,lo,hi),w in bins if within(row[at],lo,hi))

# -- Main -----------------------------------------------------------------
def show(tbl, bins):
  "Print each bin's score, column name and range."
  for (at,lo,hi),w in bins:
    what = lo if lo == hi else f"{lo} .. {hi}"
    print(f"  {w:6.2f}  {tbl.cols.names[at]:>10} : {what}")

def wins(file, repeats=20):
  "Bin once; learn on each split; return table, last bins, sorted wins."
  tbl = Tbl(csv(file))
  all = list(xbins(tbl, bins=the.bins))   # x values only: no labels used
  w = win(tbl)                            # the oracle: sees every y
  maker = lambda lab: bestBins(all, lab, top=the.top)
  out = []
  for train, test in xval(tbl.rows, repeats):
    bins, best = validate(tbl, train, test, maker, score,
                          label=the.label, check=the.check)
    out += [round(w(best))]
  return tbl, bins, sorted(out)

def _plan(file):
  "Median win on one file."
  ws = wins(file, the.repeats)[2]
  return ws[len(ws) // 2]

def main(file="~/gits/moot/optimize/misc/auto93.csv", repeats=20):
  "Show the last bins learned, all the wins, and their median."
  tbl, bins, ws = wins(file, repeats)
  show(tbl, bins)
  print("  wins", *ws)
  print("  win", ws[len(ws) // 2])
  return ws[len(ws) // 2]

# -- Tests ----------------------------------------------------------------
def test_xbins():
  "Print each x bin; check every known value sits in just one of them."
  tbl = Tbl(csv(the.file)); bins = list(xbins(tbl, the.bins))
  show(tbl, [(bin, 0) for bin in bins])
  for row in tbl.rows:
    for at in tbl.cols.x:
      n = sum(within(row[at], lo, hi) for a, lo, hi in bins if a == at)
      assert n == (row[at] != "?")

def test_best():
  "The best bins, if we could label every row."
  tbl = Tbl(csv(the.file))
  bins = bestBins(xbins(tbl, the.bins), tbl, the.top)
  show(tbl, bins)
  assert bins[0][1] < 0             # the best bin beats the mean row

def test_main():
  "Learn bins on the.file; report wins over the.repeats splits."
  assert main(the.file, repeats=the.repeats) > 0   # beats the mean row

def test_moot():
  "Median win of every csv under the.dir, the.jobs files at a time."
  ws = many(_plan, the.dir, the.jobs)
  assert ws[len(ws) // 2] > 50

if __name__ == "__main__": cli(the, globals())
