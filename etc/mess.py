#!/usr/bin/env python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=69 :
"""
mess.py : everything untidy: rival learners, charts, LaTeX tables
(c)2027 Tim Menzies, <timm@ieee.org> MIT License

Nothing in enuf*.py needs this file. It talks to them via the text
files in ../results (and rivals.tsv, the rivals' saved scores).

USAGE: ./mess.py [OPTIONS] [COMMANDS]       (read left to right)
needs: pip install numpy matplotlib lightgbm tabicl

OPTIONS (as well as those of enuf_rq.py):
  --who     rival to run: LightGBM or TabICL   = LightGBM
  --data    tables to use: design or holdout   = design

COMMANDS:"""

import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from enuf_rq import *
warnings.filterwarnings("ignore")
vars(the).update(settings(__doc__))
CELLS = 700_000                # TabICL is too slow on larger tables

# -- rivals: same shape as enuf's learners: (tbl,y) -> rows -> answers
def model(who, classes):       # torch and lightgbm must not both load
  if who == "TabICL":
    import tabicl
    m = tabicl.TabICLClassifier if classes else tabicl.TabICLRegressor
    return m(device=os.getenv("DEVICE", "cpu"), random_state=0)
  import lightgbm
  m = lightgbm.LGBMClassifier if classes else lightgbm.LGBMRegressor
  return m(verbose=-1, random_state=0, n_jobs=2)

def rival(who):                # new learners, for one table
  import numpy as np
  code = {}                    # {(column, symbol): integer}
  def encoder(tbl):            # rows -> numbers; "?" -> the median
    nums = [at for at in tbl.x if type(tbl.cols[at]) is Num]
    syms = [at for at in tbl.x if type(tbl.cols[at]) is Sym]
    def raw(rows):
      return np.array(
        [[np.nan if r[at] == "?" else r[at] for at in nums] +
         [code.setdefault((at, r[at]), len(code)) for at in syms]
         for r in rows], float)
    X    = raw(tbl.rows)
    fill = np.nan_to_num(np.nanmedian(X, axis=0))
    def enc(rows): m = raw(rows); return np.where(np.isnan(m), fill, m)
    return enc
  def regress(tbl, y):
    enc = encoder(tbl); m = model(who, False)
    m.fit(enc(tbl.rows), np.array([y(r) for r in tbl.rows], float))
    return lambda rows: [float(v) for v in m.predict(enc(rows))]
  def classify(tbl, y):
    enc = encoder(tbl); m = model(who, True)
    names = {str(y(r)): y(r) for r in tbl.rows}
    m.fit(enc(tbl.rows), [str(y(r)) for r in tbl.rows])
    ks = [names[k] for k in m.classes_]
    return lambda rows: [dict(zip(ks, map(float, p)))
                         for p in m.predict_proba(enc(rows))]
  def optimize(tbl, y):        # move to a good row; keep best guess
    guess = regress(tbl, y)
    rows  = sorted(tbl.rows, key=y)
    best  = Tbl([tbl.names, *rows[:int(len(rows) ** .5)]])
    goals = [[c.mid() if c.n else "?" for c in best.cols]] + rows[:7]
    most  = max(the.top, ceil(len(tbl.x) / the.part))
    def toward(r, goal):
      gap = lambda at: 1 if r[at] == "?" else (
                       tbl.cols[at].gap(r[at], goal[at]))
      ats = sorted((at for at in tbl.x if goal[at] != "?"),
                   key=lambda at: -gap(at))[:most]
      return [goal[at] if at in ats else v for at,v in enumerate(r)]
    def plan(rows):
      tries = [[toward(r, g) for g in goals] for r in rows]
      ys    = guess([r for rs in tries for r in rs])
      n     = len(goals)
      return [rs[min(range(n), key=lambda j: ys[i*n + j])]
              for i,rs in enumerate(tries)]
    return plan
  return dict(regress=regress, classify=classify, optimize=optimize)

def test_rival():
  "run one rival (see --who, --data); save to results/"
  file = f"{HERE}/results/rerun_{the.who}_{the.data}.tsv"
  done = {l.split("\t")[3] + l.split("\t")[1] for l in open(file)
          } if os.path.exists(file) else set()
  with open(file, "a") as fp:  # can be stopped, then restarted
    for j in jobs(the.data):
      if j.file + j.task in done: continue
      tbl,_ = load(j)
      if (j.task != "optimize" and len(tbl.names) *
          min(the.train, len(tbl.rows)//2) > CELLS): continue
      out = score(j, rival(the.who))
      print(j.set, j.task, j.kind, j.file, the.who,
            *[f"{x:.4f}" for x in out], sep="\t", file=fp, flush=True)
      print(f"{j.task:9} {out[0]:6.1f} {j.file}", flush=True)

# -- charts, tables -------------------------------------------------
STYLE = {"TabICL": ("#111111", 1.2), "LightGBM": ("#2563a8", 1.1),
         "ENUF": ("#c22f2f", 2), "ENUF2": ("#d98200", 1.4)}
YARD  = {"regress": ("regression", "100 (1 - MAE/MAE0)", -40, 104),
         "classify": ("classification", "macro AUC", 0, 104),
         "optimize": ("optimization", "improvement", -20, 155)}
KIND  = {"se": "SE", "nonse": "non-SE"}

def results(data):
  file = dict(design="rq3", holdout="rq6")[data]
  rows = list(saved(f"{HERE}/results/{file}.tsv"))
  return groups(rows + rivals(rows), 1, 2)

def label(task, k): return k + "5" * (k + task == "ENUFoptimize")

def test_chart():
  "draw results/chart_design.pdf (or holdout: see --data)"
  import matplotlib; matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.ticker import MaxNLocator
  plt.rcParams.update({"font.size": 9})
  got = results(the.data)
  fig, axs = plt.subplots(3, 2, figsize=(11, 8.5))
  for row,task in zip(axs, TASKS):
    name, yard, lo, hi = YARD[task]
    for ax,kind in zip(row, KIND):
      who   = {k[0]: {r[3]: r for r in v}
               for k,v in groups(got[task, kind], 4).items()}
      files = sorted(who["TabICL"], key=lambda f: who["TabICL"][f][5])
      ys    = {k: [d[f][5] for f in files] for k,d in who.items()}
      ranks = rank({k: [-y for y in v] for k,v in ys.items()})
      for k in sorted(ys, key=lambda k: -mean(ys[k])):
        num = adds(ys[k], Num()); sd = (num.m2 / (num.n - 1)) ** .5
        txt = (f"{label(task, k)}  {num.mu:.0f}$\\pm${sd:.0f}"
               f"  (rank {ranks[k]})")
        if task == "optimize":  # 1.98 shows as 2; 6.5 as 6
          n = int(round(mean(r[7] for r in who[k].values()), 1))
          txt += f" ({n} changes)"
        ax.plot(range(num.n), ys[k], color=STYLE[k][0], label=txt,
                lw=STYLE[k][1], marker="o", ms=2.2)
      ax.set_title(f"{name}, {KIND[kind]} data ({len(files)} sets)",
                   loc="left", fontsize=10)
      ax.set_ylabel(yard); ax.set_ylim(lo, hi)
      if task == "optimize": ax.set_yticks(range(-20, 101, 20))
      ax.xaxis.set_major_locator(MaxNLocator(integer=True))
      ax.grid(axis="y", color="#000", alpha=.18, lw=.5)
      ax.legend(fontsize=7, edgecolor="none", labelspacing=.2,
                loc="upper left" if task == "optimize" or
                (task, kind, the.data) == ("regress", "nonse", "design")
                else "lower right")
      for q in ("top", "right"): ax.spines[q].set_visible(False)
  for ax in axs[-1]: ax.set_xlabel("data sets, sorted by TabICL")
  fig.text(.01, .012, "More is better in every panel. Legend: mean "
    "$\\pm$ sd (statistical rank within the panel); optimization adds "
    "mean columns changed (rounded down).\nENUF, ENUF5: use the "
    "largest max(5, |x|/3) effects. ENUF2: stops after two changes.",
    fontsize=7.5, color="#444")
  fig.tight_layout(rect=(0, .05, 1, 1))
  out = f"{HERE}/results/chart_{the.data}.pdf"
  fig.savefig(out); print("wrote", out)

def test_latex():
  "write results/table_design.tex (or holdout: see --data)"
  out = f"{HERE}/results/table_{the.data}.tex"
  with open(out, "w") as fp:
    p = lambda *l: print(*l, file=fp)
    p(r"\begin{tabular}{@{}llrlrrr@{}}\toprule")
    p(r"task & data & sets & learner & rank & mean & sd\\")
    for (task,kind),rs in sorted(results(the.data).items()):
      who   = {k[0]: [r[5] for r in v] for k,v in groups(rs, 4).items()}
      ranks = rank({k: [-y for y in v] for k,v in who.items()}); p(r"\midrule")
      for k in sorted(who, key=lambda k: -mean(who[k])):
        num = adds(who[k], Num())
        p(f"{task} & {KIND[kind]} & {num.n} & {label(task, k)} & {ranks[k]} &",
          rf"{num.mu:.1f} & {(num.m2/(num.n-1))**.5:.0f}\\")
    p(r"\bottomrule\end{tabular}")
  print("wrote", out)

if __name__ == "__main__": cli(the, {k: v for k,v in globals().items()
  if k[:5] != "test_" or v.__module__ == "__main__"})
