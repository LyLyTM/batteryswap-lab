"""Benchmark tables for batteryswap-lab.  All costs are exact Fractions
(minutes per rider); printed rounded to 2 decimals."""
import copy
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batteryswap_lab.core import (Cabinet, LinearPredictor, Predictor,
                                  Station, make_riders, mean_cost,
                                  optimal_assignment, run_day, run_days,
                                  two_cabinets)

CABS = two_cabinets(cap=4, charged=4, charge=F(60))
BATCH = make_riders(16, lambda k: (F(5), F(12)), gap=F(10), batch=4)
SEQ = make_riders(20, lambda k: (F(5), F(12)), gap=F(5), batch=1)


def r(x):
    return "  -  " if x is None else f"{float(x):7.2f}"


def series(av):
    return " ".join(f"{float(mean_cost(v)):6.1f}" for v in av)


def last5(av):
    return sum(mean_cost(v) for v in av[-5:]) / 5


print("== 1. Baselines, batch herding scenario (16 riders, batches of 4,")
print("      travel 5/12, cap 4+4, charge 60, delay 15) ==")
for regime in ["no_info", "stock", "stock_current", "eta", "oracle"]:
    v = run_day(CABS, BATCH, regime=regime, delay=F(15))
    split = [sum(1 for x in v if x.cabinet == i) for i in range(2)]
    print(f"{regime:14s} cost {r(mean_cost(v))}  split {split}")
print(f"{'optimal DP':14s} cost {r(optimal_assignment(CABS, BATCH) / 16)}")

print("\n== 2. Load sweep (sequential riders, delay 20, last-5-day mean) ==")
print("riders gap | no_info stock current eta oracle | lin-online nightly tabular")
for n, gap in [(8, 10), (12, 8), (16, 6), (20, 5), (24, 4), (32, 3)]:
    rr = make_riders(n, lambda k: (F(5), F(12)), gap=F(gap), batch=1)
    base = [mean_cost(run_day(CABS, rr, regime=reg, delay=F(20)))
            for reg in ["no_info", "stock", "stock_current", "eta",
                        "oracle"]]
    av, _ = run_days(CABS, [rr] * 10, train="online", delay=F(20),
                     predictor=LinearPredictor(4))
    av2, _ = run_days(CABS, [rr] * 10, train="nightly", delay=F(20),
                      predictor=LinearPredictor(4))
    av3, _ = run_days(CABS, [rr] * 10, train="online", delay=F(20),
                      predictor=Predictor())
    print(f"{n:4d} {gap:4d} | " + " ".join(r(x) for x in base) +
          " | " + " ".join(r(last5(a)) for a in (av, av2, av3)))

print("\n== 3. Delay sweep (20 sequential riders) ==")
print("delay | stock eta | tabular-online nightly-linear (last 5)")
for delay in [0, 5, 10, 20, 30, 45, 60, 90]:
    s = mean_cost(run_day(CABS, SEQ, regime="stock", delay=F(delay)))
    e = mean_cost(run_day(CABS, SEQ, regime="eta", delay=F(delay)))
    av, _ = run_days(CABS, [SEQ] * 10, train="online", delay=F(delay),
                     predictor=Predictor())
    av2, _ = run_days(CABS, [SEQ] * 10, train="nightly", delay=F(delay),
                      predictor=LinearPredictor(4))
    print(f"{delay:4d}  | {r(s)} {r(e)} | {r(last5(av))} {r(last5(av2))}")

print("\n== 4. Day-by-day cost, batch scenario, delay 15 (12 days) ==")
for name, train, pred, kw in [
        ("tabular online", "online", Predictor(), {}),
        ("linear online", "online", LinearPredictor(4), {}),
        ("linear individual", "individual", None, {}),
        ("linear nightly w=1", "nightly", LinearPredictor(4), {}),
        ("linear blend w=0.3", "blend", LinearPredictor(4),
         {"blend_alpha": F(3, 10)}),
        ("linear cumulative", "cumulative", LinearPredictor(4), {}),
        ("tabular nightly", "nightly", Predictor(), {}),
        ("tabular blend 1/2", "blend", Predictor(),
         {"blend_alpha": F(1, 2)})]:
    av, p = run_days(CABS, [BATCH] * 12, train=train, delay=F(15),
                     predictor=copy.deepcopy(pred), **kw)
    eff = (f" display_effect={float(p.display_effect()):.1f}"
           if hasattr(p, "display_effect") else "")
    print(f"{name:20s} {series(av)}{eff}")

print("\n== 5. Blend weight omega sweep (linear, batch scenario, 14 days) ==")
for om in [F(1), F(7, 10), F(1, 2), F(3, 10), F(1, 5), F(1, 10),
           F(1, 20)]:
    av, _ = run_days(CABS, [BATCH] * 14, train="blend", delay=F(15),
                     predictor=LinearPredictor(4), blend_alpha=om)
    bad = sum(1 for v in av if mean_cost(v) > 50)
    print(f"omega={float(om):.2f} bad_days={bad:2d} {series(av)}")

print("\n== 6. NLMS alpha sweep (linear online, batch scenario) ==")
for alpha in [F(1, 100), F(1, 50), F(1, 20), F(1, 10), F(1, 5)]:
    av, p = run_days(CABS, [BATCH] * 14, train="online", delay=F(15),
                     predictor=LinearPredictor(4, alpha=alpha))
    print(f"alpha={float(alpha):.2f} {series(av)} "
          f"display_effect={float(p.display_effect()):.1f}")

print("\n== 7. Predictor features at extreme delay 45 (batch scenario) ==")
print("display never refreshes within the day; richer keys = NN analogue")
for name, pred in [("shared count", Predictor()),
                   ("per-cabinet", Predictor(per_cabinet=True)),
                   ("time buckets", Predictor(buckets=4, day_len=F(40))),
                   ("per-cabinet+buckets",
                    Predictor(per_cabinet=True, buckets=4, day_len=F(40)))]:
    for train in ["online", "nightly"]:
        av, _ = run_days(CABS, [BATCH] * 8, train=train, delay=F(45),
                         predictor=copy.deepcopy(pred))
        print(f"{name:22s} {train:8s} {series(av)}")

print("\n== 8. Adoption sweep, tabular app vs stock-rule non-users ==")
print("(20 sequential riders, delay 30, last-5-day mean)")
for fa in [0, 4, 8, 10, 12, 16, 20]:
    rr = make_riders(20, lambda k: (F(5), F(12)), gap=F(5), batch=1,
                     app_fn=lambda k, fa=fa: (k % 20) < fa)
    av, _ = run_days(CABS, [rr] * 10, train="online", delay=F(30),
                     predictor=Predictor())
    def avg(app):
        vals = [mean_cost(v, app) for v in av[-5:]
                if mean_cost(v, app) is not None]
        return sum(vals) / len(vals) if vals else None
    print(f"app {fa:2d}/20  all {r(avg(None))}  app {r(avg(True))}  "
          f"non-app {r(avg(False))}")

print("\n== 9. Adoption sweep, linear app ==")
for fa in [0, 4, 8, 10, 12, 16, 20]:
    rr = make_riders(20, lambda k: (F(5), F(12)), gap=F(5), batch=1,
                     app_fn=lambda k, fa=fa: (k % 20) < fa)
    av, _ = run_days(CABS, [rr] * 10, train="online", delay=F(30),
                     predictor=LinearPredictor(4))
    def avg(app):
        vals = [mean_cost(v, app) for v in av[-5:]
                if mean_cost(v, app) is not None]
        return sum(vals) / len(vals) if vals else None
    print(f"app {fa:2d}/20  all {r(avg(None))}  app {r(avg(True))}  "
          f"non-app {r(avg(False))}")

print("\n== 10. Patience / abandonment (batch scenario, stock + tabular) ==")
for pat in [None, F(30), F(15), F(6), F(3)]:
    v = run_day(CABS, BATCH, regime="stock", delay=F(15), patience=pat)
    av, _ = run_days(CABS, [BATCH] * 8, train="online", delay=F(15),
                     predictor=Predictor(), patience=pat)
    print(f"patience={pat} stock cost {r(mean_cost(v))} legs {len(v)} "
          f"| tabular online {series(av)}")

print("\n== 11. Three cabinets (24 riders, batches of 3, delay 20) ==")
cabs3 = [Cabinet(3, 3, F(50))] * 3
r3 = make_riders(24, lambda k: (F(4), F(9), F(14)), gap=F(8), batch=3)
for regime in ["no_info", "stock", "stock_current", "eta", "oracle"]:
    print(f"{regime:14s} {r(mean_cost(run_day(cabs3, r3, regime=regime, delay=F(20))))}")
for name, train, pred in [("tabular online", "online", Predictor()),
                          ("linear nightly", "nightly", LinearPredictor(3)),
                          ("linear blend .3", "blend", LinearPredictor(3))]:
    kw = {"blend_alpha": F(3, 10)} if "blend" in name else {}
    av, _ = run_days(cabs3, [r3] * 10, train=train, delay=F(20),
                     predictor=pred, **kw)
    print(f"{name:14s} {series(av)}")

print("\n== 12. Capacity / charge-time / initial-charge sensitivity ==")
print("(batch scenario, delay 15)")
for label, cabs in [
        ("cap 2+2", two_cabinets(2, 2, F(60))),
        ("cap 4+4", CABS),
        ("cap 8+8", two_cabinets(8, 8, F(60))),
        ("charge 30", two_cabinets(4, 4, F(30))),
        ("charge 120", two_cabinets(4, 4, F(120))),
        ("A starts 1/4", [Cabinet(4, 1, F(60)), Cabinet(4, 4, F(60))]),
        ("both start 2/4", two_cabinets(4, 2, F(60)))]:
    base = [mean_cost(run_day(cabs, BATCH, regime=reg, delay=F(15)))
            for reg in ["no_info", "stock", "oracle"]]
    av, _ = run_days(cabs, [BATCH] * 10, train="nightly", delay=F(15),
                     predictor=LinearPredictor(cabs[0].capacity))
    print(f"{label:16s} no_info {r(base[0])} stock {r(base[1])} "
          f"oracle {r(base[2])} nightly-last5 {r(last5(av))}")

print("\n== 13. Exact enumeration over rider origins ==")
print("10 sequential riders, each nearer A (5,12) or B (12,5) w.p. 1/2;")
print("all 1024 patterns, exact expected cost, delay 15")
tot = {reg: F(0) for reg in ["no_info", "stock", "stock_current",
                              "eta", "oracle", "tabular"]}
for pat in product([0, 1], repeat=10):
    rr = make_riders(10, lambda k, pat=pat:
                     (F(5), F(12)) if pat[k] == 0 else (F(12), F(5)),
                     gap=F(5), batch=1)
    for reg in ["no_info", "stock", "stock_current", "eta", "oracle"]:
        tot[reg] += mean_cost(run_day(CABS, rr, regime=reg, delay=F(15)))
    av, _ = run_days(CABS, [rr] * 6, train="online", delay=F(15),
                     predictor=Predictor())
    tot["tabular"] += mean_cost(av[-1])
for reg, t in tot.items():
    print(f"{reg:14s} E[cost] {r(t / 1024)}")

print("\n== 14. Empty-cabinet share vs cost (does availability rank?) ==")
print("riders who wait on arrival, batch scenario")
for regime in ["no_info", "stock", "stock_current", "eta", "oracle"]:
    v = run_day(CABS, BATCH, regime=regime, delay=F(15))
    waited = sum(1 for x in v if x.wait > 0)
    print(f"{regime:14s} cost {r(mean_cost(v))}  riders waiting "
          f"{waited}/{len(v)}  mean wait {r(sum(x.wait for x in v)/len(v))}")

print("\n== 15. Display-effect trajectory (linear, batch scenario) ==")
print("initial effect -20.0 (5 min/pack x 4 packs); sign flip = avoid full")
for name, train, kw in [("online", "online", {}),
                        ("nightly", "nightly", {}),
                        ("blend 0.3", "blend", {"blend_alpha": F(3, 10)})]:
    pred = LinearPredictor(4)
    effects = [float(pred.display_effect())]
    for d in range(8):
        av, pred = run_days(CABS, [BATCH], train=train, delay=F(15),
                            predictor=pred, **kw)
        effects.append(float(pred.display_effect()))
    print(f"{name:10s} " + " ".join(f"{e:7.1f}" for e in effects))
