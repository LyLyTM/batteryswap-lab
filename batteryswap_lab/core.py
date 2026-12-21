"""Exact small-scale laboratory for learned wait predictions at battery
swap stations (arXiv:2612.31238).

Model (analogue, declared): K cabinets, each holding an integer number of
charged batteries.  A rider decides at a decision time, travels to the
chosen cabinet, and either swaps instantly (charged battery available)
or queues FIFO until the next battery finishes charging.  A swapped-out
depleted battery becomes charged again after a fixed charge time.
All times are Fraction, so every cost below is exact.

Information regimes
-------------------
- ``no_info``   : rider minimises travel time only.
- ``delayed``   : rider sees cabinet counts as of ``delay`` ago and
                  predicts wait 0 if the displayed count is positive,
                  else a fixed penalty.
- ``current``   : same heuristic on the true current counts.
- ``oracle``    : rider knows the exact wait they would meet at every
                  cabinet (including riders already travelling/queued).
- ``learned``   : app predicts wait from the delayed displayed count
                  (optionally per cabinet / per time bucket) with a
                  tabular predictor learned from realised waits.

Predictor training regimes: ``online`` (update after every visit),
``nightly`` (frozen within a day, retrained each night on the previous
day alone), ``cumulative`` (retrained nightly on all past days),
``blend`` (nightly fit blended with the previous model), ``ema``
(exponentially weighted online updates).

Riders who decide at the same time form a batch: they all see the same
display / predictor, which is what makes herding possible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product

F = Fraction


@dataclass(frozen=True)
class Cabinet:
    capacity: int          # total battery slots
    charged0: int          # charged batteries at day start
    charge_time: Fraction  # time for a depleted battery to recharge


@dataclass(frozen=True)
class Rider:
    decide: Fraction                 # decision time
    travel: tuple                    # travel time to each cabinet
    app: bool = True                 # uses the app / information regime


@dataclass
class Visit:
    rider: int
    cabinet: int
    decide: Fraction
    arrive: Fraction
    wait: Fraction
    displayed: int                   # delayed displayed count at decision
    predicted: Fraction
    app: bool
    travel: Fraction = F(0)
    label: Fraction = None   # training label (wait + abandon penalty)

    def __post_init__(self):
        if self.label is None:
            self.label = self.wait

    @property
    def cost(self):
        return self.travel + self.wait


class Predictor:
    """Tabular wait predictor: key -> exact running mean of waits."""

    def __init__(self, per_cabinet=False, buckets=1, day_len=None,
                 prior=None):
        self.per_cabinet = per_cabinet
        self.buckets = buckets
        self.day_len = day_len
        self.prior = prior or {}     # key -> Fraction (cold-start values)
        self.table = {}              # key -> [sum, count]
        self.blend_table = None      # key -> Fraction (blended model)

    def key(self, cabinet, displayed, decide):
        k = [displayed]
        if self.per_cabinet:
            k.append(cabinet)
        if self.buckets > 1 and self.day_len:
            frac = (decide % self.day_len) / self.day_len
            k.append(min(self.buckets - 1, int(frac * self.buckets)))
        return tuple(k)

    def predict(self, cabinet, displayed, decide, travel=F(0)):
        k = self.key(cabinet, displayed, decide)
        if self.blend_table is not None and k in self.blend_table:
            return self.blend_table[k]
        if k in self.table:
            s, n = self.table[k]
            return s / n
        if k in self.prior:
            return self.prior[k]
        # fall back to any key with the same displayed count
        vals = [(s, n) for kk, (s, n) in self.table.items()
                if kk[0] == displayed]
        if vals:
            return sum(s for s, _ in vals) / sum(n for _, n in vals)
        return F(0) if displayed > 0 else F(30)

    def observe(self, cabinet, displayed, decide, wait, weight=F(1), travel=F(0)):
        k = self.key(cabinet, displayed, decide)
        s, n = self.table.get(k, (F(0), F(0)))
        self.table[k] = (s + weight * wait, n + weight)

    def snapshot(self):
        return {k: s / n for k, (s, n) in self.table.items()}

    def load_snapshot(self, snap):
        self.table = {k: (v, F(1)) for k, v in snap.items()}
        self.blend_table = None


class Station:
    """Event-exact cabinet state.

    ``ready[i]`` is the sorted list of times at which batteries at
    cabinet i become charged (including the initially charged ones,
    ready at -inf, represented as None).  A rider arriving at time t
    takes the earliest battery ready at or before... precisely: the
    earliest ready time r; wait = max(0, r - t); the depleted battery
    they leave is ready at t + wait + charge_time.
    """

    def __init__(self, cabinets):
        self.cabinets = cabinets
        self.reset()

    def reset(self):
        self.ready = [[None] * c.charged0 +
                      [F(0)] * 0 for c in self.cabinets]
        # batteries not initially charged are assumed mid-charge,
        # ready spread over the first charge_time
        for i, c in enumerate(self.cabinets):
            missing = c.capacity - c.charged0
            for j in range(missing):
                self.ready[i].append(c.charge_time * F(j + 1, missing + 1))
            self.ready[i].sort(key=lambda r: (r is not None, r))
        self.history = []   # (time, tuple of charged counts) snapshots
        self._snap(F(0))

    def eta_at(self, i, t):
        if self.charged_at(i, t) > 0:
            return F(0)
        r = min(x for x in self.ready[i] if x is not None)
        return max(F(0), r - t)

    def _snap(self, t):
        t = max(t, F(0)) if t < 0 else t
        self.history.append((t, tuple(self.charged_at(i, t)
                                       for i in range(len(self.cabinets))),
                             tuple(self.eta_at(i, t)
                                   for i in range(len(self.cabinets)))))

    def charged_at(self, i, t):
        return sum(1 for r in self.ready[i] if r is None or r <= t)

    def displayed(self, delay, t):
        """Counts as shown to a rider deciding at t (delayed display)."""
        cut = t - delay
        snap = self.history[0][1]
        for ht, counts, _eta in self.history:
            if ht <= cut:
                snap = counts
            else:
                break
        return snap

    def displayed_eta(self, delay, t):
        cut = t - delay
        snap = self.history[0][2]
        for ht, _counts, eta in self.history:
            if ht <= cut:
                snap = eta
            else:
                break
        return snap

    def peek_wait(self, i, arrive):
        r = self.ready[i][0]
        if r is None or r <= arrive:
            return F(0)
        return r - arrive

    def serve(self, i, arrive):
        """Commit a rider arriving at ``arrive`` to cabinet i."""
        r = self.ready[i].pop(0)
        wait = F(0) if (r is None or r <= arrive) else r - arrive
        done = arrive + wait
        self.ready[i].append(done + self.cabinets[i].charge_time)
        self.ready[i].sort(key=lambda x: (x is not None, x))
        self._snap(arrive)
        return wait


class LinearPredictor:
    """Paper's linear predictor: x = (1, s, u, s*u) with s = displayed
    fraction of capacity, u = travel/10.  Initialised to the stock
    rule: w = (5, -m*cap, 0, 0) so each displayed pack is worth
    ``minutes_per_pack`` minutes of travel.  Online NLMS updates and
    nightly ridge refits are exact Fraction arithmetic."""

    def __init__(self, cap=4, minutes_per_pack=F(5), alpha=F(1, 20),
                 lam=F(1)):
        self.cap = cap
        self.mpp = minutes_per_pack
        self.alpha = alpha
        self.lam = lam
        self.w = [F(5), -minutes_per_pack * cap, F(0), F(0)]
        self.w0 = list(self.w)

    def features(self, displayed, travel):
        s = F(displayed, self.cap)
        u = travel / 10
        return (F(1), s, u, s * u)

    def predict(self, cabinet, displayed, decide, travel=F(0)):
        x = self.features(displayed, travel)
        return sum(wi * xi for wi, xi in zip(self.w, x))

    def observe(self, cabinet, displayed, decide, wait, weight=F(1),
                travel=F(0)):
        x = self.features(displayed, travel)
        err = wait - sum(wi * xi for wi, xi in zip(self.w, x))
        denom = 1 + sum(xi * xi for xi in x)
        step = self.alpha * err / denom
        self.w = [wi + step * xi for wi, xi in zip(self.w, x)]

    def display_effect(self, travel=F(5)):
        """Predicted wait change when display goes empty -> full."""
        return (self.predict(0, self.cap, F(0), travel) -
                self.predict(0, 0, F(0), travel))

    def nightly_fit(self, records, omega=F(1)):
        """Ridge fit on records [(displayed, travel, label)], then
        w <- (1-omega) w + omega w_fit.  Exact normal equations."""
        if len(records) < 4:
            return False
        A = [[F(0)] * 4 for _ in range(4)]
        b = [F(0)] * 4
        for displayed, travel, y in records:
            x = self.features(displayed, travel)
            for i in range(4):
                b[i] += x[i] * y
                for j in range(4):
                    A[i][j] += x[i] * x[j]
        for i in range(4):
            A[i][i] += self.lam
        w_fit = solve_exact(A, b)
        self.w = [(1 - omega) * wi + omega * fi
                  for wi, fi in zip(self.w, w_fit)]
        return True


def solve_exact(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [x - f * y for x, y in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


def choose(rider, station, regime, delay, predictor=None, penalty=F(30),
           tie="first", minutes_per_pack=F(5), nonapp_regime="stock"):
    """Return (cabinet, predicted_wait, displayed_counts)."""
    if not rider.app:
        regime = nonapp_regime
    disp = station.displayed(delay, rider.decide)
    eta = station.displayed_eta(delay, rider.decide)
    scores = []
    for i, trav in enumerate(rider.travel):
        if regime == "no_info":
            pred = F(0)
        elif regime == "stock":
            pred = -minutes_per_pack * disp[i]
        elif regime == "stock_current":
            pred = -minutes_per_pack * station.charged_at(i, rider.decide)
        elif regime == "eta":
            pred = eta[i]
        elif regime == "delayed":
            pred = F(0) if disp[i] > 0 else penalty
        elif regime == "current":
            shown = station.charged_at(i, rider.decide)
            pred = F(0) if shown > 0 else penalty
        elif regime == "oracle":
            pred = station.peek_wait(i, rider.decide + trav)
        elif regime == "learned":
            pred = predictor.predict(i, disp[i], rider.decide, trav)
        else:
            raise ValueError(regime)
        scores.append((trav + pred, i, pred))
    best = min(s[0] for s in scores)
    cands = [s for s in scores if s[0] == best]
    if tie == "first":
        _, i, pred = cands[0]
    elif tie == "last":
        _, i, pred = cands[-1]
    else:
        raise ValueError(tie)
    return i, pred, disp


def _pred_for(predictor, rider_idx):
    if isinstance(predictor, (list, tuple)):
        return predictor[rider_idx]
    return predictor


def run_day(cabinets, riders, regime="stock", delay=F(8),
            predictor=None, penalty=F(30), train="online",
            day_offset=F(0), tie="first", minutes_per_pack=F(5),
            nonapp_regime="stock", patience=None, abandon_penalty=F(6)):
    """Simulate one day.  Riders deciding at the same time decide as a
    batch on identical information; service is committed in arrival
    order within the batch (ties by rider index).  With ``patience``
    set, a rider whose wait would exceed it abandons after that long
    and re-chooses among the other cabinets (label = patience +
    abandon_penalty for the first cabinet, as in the paper)."""
    station = Station(cabinets)
    visits = []
    order = sorted(range(len(riders)),
                   key=lambda r: (riders[r].decide, r))
    batches = []
    for r in order:
        if batches and riders[batches[-1][0]].decide == riders[r].decide:
            batches[-1].append(r)
        else:
            batches.append([r])
    for batch in batches:
        decisions = []
        for r in batch:
            rider = riders[r]
            i, pred, disp = choose(rider, station, regime, delay,
                                   _pred_for(predictor, r), penalty, tie,
                                   minutes_per_pack, nonapp_regime)
            decisions.append((rider.decide + rider.travel[i], r, i,
                              pred, disp[i]))
        decisions.sort()
        for arrive, r, i, pred, shown in decisions:
            rider = riders[r]
            wait = station.peek_wait(i, arrive)
            if (patience is not None and wait > patience
                    and len(cabinets) > 1):
                # abandon: record leg, then travel to best other cabinet
                v = Visit(r, i, rider.decide + day_offset,
                          arrive + day_offset, patience, shown, pred,
                          rider.app, travel=rider.travel[i],
                          label=patience + abandon_penalty)
                visits.append(v)
                _observe(predictor, r, rider, i, shown, v, train)
                others = [j for j in range(len(cabinets)) if j != i]
                j = min(others, key=lambda j: rider.travel[j])
                arrive2 = arrive + patience + rider.travel[j]
                wait2 = station.serve(j, arrive2)
                disp2 = station.displayed(delay, rider.decide)
                v2 = Visit(r, j, rider.decide + day_offset,
                           arrive2 + day_offset, wait2, disp2[j], F(0),
                           rider.app, travel=rider.travel[j])
                visits.append(v2)
                _observe(predictor, r, rider, j, disp2[j], v2, train)
                continue
            wait = station.serve(i, arrive)
            v = Visit(r, i, rider.decide + day_offset,
                      arrive + day_offset, wait, shown, pred, rider.app,
                      travel=rider.travel[i])
            visits.append(v)
            _observe(predictor, r, rider, i, shown, v, train)
    return visits


def _observe(predictor, r, rider, cabinet, shown, visit, train):
    if predictor is not None and train == "online" and rider.app:
        _pred_for(predictor, r).observe(cabinet, shown, visit.decide,
                                        visit.label,
                                        travel=visit.travel)


def mean_cost(visits, app=None):
    vs = [v for v in visits if app is None or v.app == app]
    if not vs:
        return None
    # cost per rider: sum legs of the same rider
    per = {}
    for v in vs:
        per[v.rider] = per.get(v.rider, F(0)) + v.cost
    return sum(per.values()) / len(per)


def mean_wait(visits, app=None):
    vs = [v for v in visits if app is None or v.app == app]
    if not vs:
        return None
    return sum(v.wait for v in vs) / len(vs)


def run_days(cabinets, day_riders, regime="learned", delay=F(8),
             train="nightly", blend_alpha=None, predictor=None,
             penalty=F(30), tie="first", minutes_per_pack=F(5),
             nonapp_regime="stock", patience=None):
    """Simulate repeated days with a learning predictor.

    Training regimes: online / individual (one predictor per rider,
    online) / nightly (previous day only) / cumulative (all past
    days) / blend (alpha of the nightly fit, 1-alpha of the old
    model; the paper's omega).  Works for tabular and linear
    predictors.  Returns (per-day visits, predictor).
    """
    if predictor is None:
        predictor = Predictor()
    if train == "individual" and not isinstance(predictor, (list, tuple)):
        n = max(len(r) for r in day_riders)
        predictor = [LinearPredictor(cap=cabinets[0].capacity,
                                     minutes_per_pack=minutes_per_pack)
                     for _ in range(n)]
    all_visits = []
    history = []
    for d, riders in enumerate(day_riders):
        online = train in ("online", "individual")
        visits = run_day(cabinets, riders, regime, delay, predictor,
                         penalty, train="online" if online else "none",
                         day_offset=F(d) * 10**6, tie=tie,
                         minutes_per_pack=minutes_per_pack,
                         nonapp_regime=nonapp_regime, patience=patience)
        if not online:
            source = visits if train in ("nightly", "blend") \
                else history + visits
            records = [(v.displayed, v.travel, v.label)
                       for v in source if v.app]
            if isinstance(predictor, LinearPredictor):
                omega = blend_alpha if (train == "blend"
                                        and blend_alpha is not None) \
                    else F(1)
                predictor.nightly_fit(records, omega)
            else:
                fresh = Predictor(predictor.per_cabinet,
                                  predictor.buckets, predictor.day_len,
                                  predictor.prior)
                for v in source:
                    if v.app:
                        fresh.observe(v.cabinet, v.displayed, v.decide,
                                      v.label, travel=v.travel)
                if train == "blend":
                    alpha = blend_alpha if blend_alpha is not None \
                        else F(1, 2)
                    old = predictor.snapshot()
                    if predictor.blend_table:
                        old = dict(predictor.blend_table)
                    new = fresh.snapshot()
                    predictor.blend_table = {
                        k: alpha * new.get(k, old.get(k, F(0))) +
                        (1 - alpha) * old.get(k, new.get(k, F(0)))
                        for k in set(old) | set(new)}
                    predictor.table = fresh.table
                else:
                    predictor.table = fresh.table
                    predictor.blend_table = None
        history += visits
        all_visits.append(visits)
    return all_visits, predictor


def optimal_assignment(cabinets, riders):
    """Exact DP/brute-force optimum: assign each rider (in decision
    order, service committed in that order) to a cabinet minimising
    total cost.  Small instances only."""
    best = [None]

    def rec(idx, ready, total):
        if best[0] is not None and total >= best[0]:
            return
        if idx == len(riders):
            best[0] = total
            return
        rider = riders[idx]
        for i, trav in enumerate(rider.travel):
            arrive = rider.decide + trav
            r = ready[i][0]
            wait = F(0) if (r is None or r <= arrive) else r - arrive
            new_ready = [list(x) for x in ready]
            new_ready[i].pop(0)
            new_ready[i].append(arrive + wait +
                                cabinets[i].charge_time)
            new_ready[i].sort(key=lambda x: (x is not None, x))
            rec(idx + 1, new_ready, total + trav + wait)

    st = Station(cabinets)
    rec(0, [list(x) for x in st.ready], F(0))
    return best[0]


def make_riders(n, travel_fn, start=F(0), gap=F(5), app_fn=None,
                batch=1):
    riders = []
    for k in range(n):
        decide = start + gap * (k // batch)
        riders.append(Rider(decide, tuple(travel_fn(k)),
                            app_fn(k) if app_fn else True))
    return riders


def two_cabinets(cap=4, charged=4, charge=F(60)):
    return [Cabinet(cap, charged, charge), Cabinet(cap, charged, charge)]
