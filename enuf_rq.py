#!/usr/bin/env python3 -B
# vim: set et ts=2 sw=2 sts=2 cc=69 :
"""
enuf_rq.py : answer the paper's research questions, over many tables
(c)2027 Tim Menzies, <timm@ieee.org> MIT License

USAGE: ./enuf_rq.py [OPTIONS] [COMMANDS]    (read left to right)

OPTIONS (as well as those of enuf_eg.py):
  --moot    where the data lives        = ~/gits/moot
  --hold    where the holdout data lives = ~/gits/moot/holdout
  --sets    use this many small tables, per group (0: all) = 0
  --jobs    tables to run, at the same time       = 7
  --train   most rows to learn from               = 4000
  --test    most rows to predict                  = 1000
  --todo    most rows to optimize                 = 100
  --task    for --one: regress, classify or optimize = optimize
  --near    rows searched, when judging a change  = 128

COMMANDS:
  --all       run all of the following"""

import ast, time
from glob import glob
from multiprocessing import get_context
import enuf
from enuf_eg import *

vars(the).update(settings(__doc__))
HERE  = os.path.dirname(os.path.abspath(__file__))
TASKS = "regress", "classify", "optimize"

# -- learners: (tbl, y) -> (rows -> one answer per row) -------------
def many(name):                # call the learner in enuf.py
  def learn(tbl, y):
    f = getattr(enuf, name)(tbl, y)
    return lambda rows: [f(r) for r in rows]
  return learn

ENUF = {t: many(t) for t in TASKS}

# -- score one table ------------------------------------------------
def load(job):
  root = the.hold if job.set == "holdout" else the.moot
  names,*rows = csv(job.file if job.file[0] in "~/" else
                    f"{root}/{job.file}")
  tbl = Tbl([names, *rows])
  if   job.task == "optimize" : y = yfun(tbl)
  elif any(s[-1] == "!" for s in names): y = klass(tbl)
  elif len(tbl.y) == 1        : y = lambda r: r[tbl.y[0]]
  else                        : y = yfun(tbl)
  return tbl, y

def score(job, learners=ENUF): # -> (score, secs per fold, changes)
  tbl, y = load(job)
  how = improve if job.task == "optimize" else predict
  out = list(how(job, tbl, y, learners[job.task]))
  return tuple(map(mean, zip(*out)))

def predict(job, tbl, y, learn):
  for train,test in xval([r for r in tbl.rows if y(r) != "?"]):
    train, test = train[:the.train], test[:the.test]
    ys = [y(r) for r in test]
    if job.task == "classify" and len({y(r) for r in train}) < 2:
      continue
    t0   = time.time()
    got  = learn(Tbl([tbl.names, *train]), y)(test)
    secs = time.time() - t0
    if job.task == "classify": # AUC, averaged over all classes
      s = 100 * mean(auc([(d.get(k, 0), y1 == k)
                          for d,y1 in zip(got, ys)]) for k in set(ys))
    else:                      # 100 = perfect, 0 = guess the mean
      mu = mean(map(y, train))
      s  = 100 * (1 - sum(abs(a - b) for a,b in zip(got, ys)) /
                      (sum(abs(mu - b) for b in ys) + 1e-32))
    yield s, secs, 0

def improve(job, tbl, y, learn):
  ys   = [y(r) for r in tbl.rows] # 100 = average row becomes best
  unit = (mean(ys) - min(ys) + 1e-32) / 100
  for train,test in xval(tbl.rows):
    todo = random.sample(test, min(the.todo, len(test)))
    near = [random.sample([r1 for r1 in test if r1 is not r],
                          min(the.near, len(test) - 1)) for r in todo]
    t0   = time.time()
    few  = Tbl([tbl.names, *train[:the.budget]])
    new  = learn(few, yfun(few))(todo)
    secs = time.time() - t0
    yield (mean((y(closest(tbl, r, rs)) - y(closest(tbl, r1, rs)))
                for r,r1,rs in zip(todo, new, near)) / unit,
           secs,
           mean(sum(r[at] != r1[at] for at in tbl.x)
                for r,r1 in zip(todo, new)))

def closest(tbl, row, rows):   # the judge: a real row, like this one
  def dist(r):
    return sum(1 if "?" in (r[at], row[at]) and r[at] == row[at] else
               far(tbl.cols[at], r[at], row[at])**2 for at in tbl.x)
  return min(rows, key=dist)

def far(col, a, b):            # as gap, but assume the worst for "?"
  if "?" not in (a, b): return col.gap(a, b)
  if type(col) is Sym : return a != b
  v = norm(col, b if a == "?" else a)
  return max(v, 1 - v)

# -- score many tables ----------------------------------------------
def jobs(set, tasks=TASKS):    # from etc/data.tsv, small tables first
  out, seen = [], {}
  for l in open(f"{HERE}/etc/data.tsv"):
    j = o(**dict(zip(("set","task","kind","file"), l.split())))
    if j.set == set and j.task in tasks: out.append(j)
  root = os.path.expanduser(the.hold if set == "holdout" else the.moot)
  if not os.path.isdir(root): sys.exit(f"no data at {root}")
  size = lambda j: os.path.getsize(f"{root}/{j.file}")
  for j in sorted(out, key=size):
    k = j.task, j.kind
    seen[k] = seen.get(k, 0) + 1
    if not the.sets or seen[k] <= the.sets: yield j

def pmap(f, xs):               # run f on many cores, biggest first
  with get_context("fork").Pool(the.jobs) as pool:
    yield from pool.imap_unordered(f, list(xs)[::-1])

# -- variants of enuf: (tasks, new settings, new functions) ---------
ALL, C, O = TASKS, TASKS[1:2], TASKS[2:]
MANY      = 10**6

def justColumnBins(model, row): # as modelBins, but skip the tree
  return [b for b in model.columnBins if has(b.test, row)]

MAIN = {"ENUF"          : (ALL, {}, {}),
        "less-than-ENUF": (O, dict(top=3, part=MANY), {})}

ABLATE = {
  "ENUF"             : (ALL, {}, {}),
  "top 1 column"     : (ALL, dict(top=1, part=MANY), {}),
  "top 3 columns"    : (ALL, dict(top=3, part=MANY), {}),
  "top 5 columns"    : (ALL, dict(part=MANY), {}),
  "all columns"      : (ALL, dict(top=MANY), {}),
  "3 bins"           : (ALL, dict(bins=3), {}),
  "16 bins"          : (ALL, dict(bins=16), {}),
  "1 row per leaf"   : (ALL, dict(leaf=1), {}),
  "10 rows per leaf" : (ALL, dict(leaf=10), {}),
  "trust small bins" : (ALL, dict(few=0), {}),
  "1 round"          : (ALL, dict(rounds=1), {}),
  "20 rounds"        : (ALL, dict(rounds=20), {}),
  "swap the rates"   : (ALL, dict(rate=the.krate, krate=the.rate), {}),
  "just tree bins"   : (ALL, {}, dict(modelColumnBins=lambda _: [])),
  "just column bins" : (ALL, {}, dict(modelBins=justColumnBins)),
  "do not snap"      : (O, {}, dict(optimizeSnap=lambda tbl,at,v: v))}

def variant(arm, f, *l):       # run f(*l) with enuf changed, briefly
  _, sets, funs = arm
  olds = {k: vars(the)[k] for k in sets}
  oldf = {k: vars(enuf)[k] for k in funs}
  vars(the).update(sets); vars(enuf).update(funs)
  try: return f(*l)
  finally: vars(the).update(olds); vars(enuf).update(oldf)

def scores(job, arms):         # -> rows for a report
  return [(job.set, job.task, job.kind, job.file, who,
           *variant(arm, score, job))
          for who,arm in arms.items() if job.task in arm[0]]

def main(job)  : return scores(job, MAIN)
def ablate(job): return scores(job, ABLATE)

# -- reports --------------------------------------------------------
def save(file, rows):
  with open(f"{HERE}/results/{file}.tsv", "w") as fp:
    for r in sorted(rows):
      print(*[f"{x:.4f}" if type(x) is float else x for x in r],
            sep="\t", file=fp)

def saved(file):               # rows, as written by save
  for l in open(file):
    *r, a, b, c = l.rstrip("\n").split("\t")
    yield *r, float(a), float(b), float(c)

def rivals(rows):              # saved scores, for the same tables
  seen, out = {tuple(r[:4]) for r in rows}, {}
  for f in [f"{HERE}/etc/rivals.tsv", # reruns override old scores
            *sorted(glob(f"{HERE}/tables/rerun_*.tsv"))]:
    for r in saved(f):
      if r[:4] in seen: out[r[:5]] = r
  return list(out.values())

def runtimes(rows):            # secs to learn, then apply; all folds
  print("\ntotal secs, over all tables")
  for (who,),rs in groups(rows, 4).items():
    print(f"  {who:15}{10 * sum(r[6] for r in rs):9.1f}  "
          f"({len({(r[1], r[3]) for r in rs})} problems)")

def run_all(set, file, f=main):
  t0   = time.time()
  rows = [r for rs in pmap(f, jobs(set)) for r in rs]
  if the.sets: file = "quick_" + file # keep the full results
  save(file, rows)
  print(f"[{time.time() - t0:.0f} secs; see results/{file}.tsv]")
  return rows

def groups(rows, *ats):        # {(values of ats): rows}
  out = {}
  for r in rows: out.setdefault(tuple(r[at] for at in ats), []).append(r)
  return out

def report(rows):              # who wins, for each task and kind?
  print(f"\n{'task':9}{'kind':6}{'sets':>5}  {'who':9}{'rank':>4}",
        f"{'mean':>6}{'sd':>5}{'secs':>9}{'total':>9}{'changes':>8}")
  for (task,kind),rs in sorted(groups(rows, 1, 2).items()):
    who  = {k[0]: v for k,v in groups(rs, 4).items()}
    ranks = rank({k: [-r[5] for r in v] for k,v in who.items()})
    print()
    for k in sorted(who, key=lambda k: -mean(r[5] for r in who[k])):
      xs = adds([r[5] for r in who[k]], Num())
      sd = (xs.m2 / max(1, xs.n - 1)) ** .5
      print(f"{task:9}{kind:6}{xs.n:5}  {k:9}{ranks[k]:4}",
            f"{xs.mu:6.1f}{sd:5.0f}{median(r[6] for r in who[k]):9.3f}"
            f"{10 * sum(r[6] for r in who[k]):9.1f}", # all folds
            f"{mean(r[7] for r in who[k]):7.1f}" if task[0] == "o"
            else "")

# -- research questions ---------------------------------------------
def test_one():
  "score one table (see --file, --task)"
  print(score(o(set="design", task=the.task, file=the.file)))

def test_rq1():
  "is enuf simple? count lines of code, per task"
  src   = open(enuf.__file__).read()
  lines = src.split("\n")
  defs  = {d.name: d for d in ast.parse(src).body
           if type(d) in (ast.FunctionDef, ast.ClassDef)}
  size  = lambda d: sum(l.split("#")[0].strip() != ""
                        for l in lines[d.lineno-1 : d.end_lineno])
  def uses(name, seen):        # everything a task calls, directly or not
    if name in defs and name not in seen:
      seen.add(name)
      for n in ast.walk(defs[name]):
        if type(n) is ast.Name: uses(n.id, seen)
    return seen
  need = {t: uses(t, set()) for t in TASKS}
  core = set.intersection(*need.values())
  loc  = lambda names: sum(size(defs[k]) for k in names)
  print("shared by all tasks:", loc(core), "lines")
  for t in TASKS: print(f"{t:>19}: +{loc(need[t] - core)} lines")

def test_rq2():
  "is enuf fast? secs per fold, one table at a time (slow to run)"
  was, the.jobs = the.jobs, 1
  rows = run_all("design", "rq2"); the.jobs = was
  rows += rivals(rows); report(rows); runtimes(rows)
  for (task,),rs in groups(rows, 1).items():
    print(f"\n{task}, median secs per fold")
    for (who,),rs1 in groups(rs, 4).items():
      print(f"  {who:9} {median(r[6] for r in rs1):8.3f}")

def test_rq3():
  "is enuf competent? compare to TabICL, LightGBM"
  rows = run_all("design", "rq3"); report(rows + rivals(rows))

def explained(job):            # columns used to explain one row
  tbl, y = load(job)
  train, test = next(xval([r for r in tbl.rows if y(r) != "?"]))
  if job.task == "optimize": train = train[:the.budget]
  few  = Tbl([tbl.names, *train[:the.train]])
  y1   = yfun(few) if job.task == "optimize" else y
  if job.task == "optimize":
    plan = optimize(few, y1)
    size = lambda r: sum(a != b for a,b in zip(r, plan(r)))
  else:
    model = Model(few, y1, Sym if job.task == "classify" else Num)
    def size(r):               # for classes, explain the winner
      k = max(model.tree.here.klasses(),
              key=lambda k: modelGuess(model, r, k))
      return len(modelTop(model, modelTotals(model, r, k)))
  return [(job.set, job.task, job.kind, job.file, "ENUF",
           median(map(size, test[:200])), len(tbl.x))]

def test_rq4():
  "is enuf understandable? count columns in an explanation"
  rows = run_all("design", "rq4", explained)
  print(f"\n{'task':9}{'sets':>5}  percentiles: 10  30  50  70  90")
  for (task,),rs in groups(rows, 1).items():
    ns = sorted(r[5] for r in rs)
    print(f"{task:9}{len(ns):5}{'':14}",
          *[f"{ns[len(ns)*p//100]:3}" for p in (10,30,50,70,90)])

def test_rq5():
  "is any part of enuf superfluous? change it, see what happens"
  rows = run_all("design", "rq5", ablate)
  got  = {k: r[5] for r in rows for k in [(r[1], r[3], r[4])]}
  print(f"\nchange in mean score\n{'':22}", *[f"{t:>9}" for t in TASKS])
  for who in ABLATE:
    print(f"{who:22}", end="")
    for t in TASKS:
      ds = [v - got[t1, f, "ENUF"] for (t1,f,w),v in got.items()
            if t1 == t and w == who]
      print(f"{mean(ds):+10.1f}" if ds else f"{'':>10}", end="")
    print()

def test_rq6():
  "do these results hold on tables never used to design enuf?"
  was, the.jobs = the.jobs, 1  # one at a time, for clean runtimes
  rows = run_all("holdout", "rq6"); the.jobs = was
  rows += rivals(rows); report(rows); runtimes(rows)

if __name__ == "__main__": cli(the, globals())
