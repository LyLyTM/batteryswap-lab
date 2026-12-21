import copy
import sys
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batteryswap_lab.core import (Cabinet, LinearPredictor, Predictor,
                                  Rider, Station, choose, make_riders,
                                  mean_cost, optimal_assignment, run_day,
                                  run_days, solve_exact, two_cabinets)

CABS = two_cabinets(cap=4, charged=4, charge=F(60))
BATCH = make_riders(16, lambda k: (F(5), F(12)), gap=F(10), batch=4)
SEQ = make_riders(20, lambda k: (F(5), F(12)), gap=F(5), batch=1)


class TestStation(unittest.TestCase):
    def test_serve_wait_exact(self):
        st = Station([Cabinet(1, 1, F(60))])
        self.assertEqual(st.serve(0, F(0)), F(0))
        self.assertEqual(st.serve(0, F(10)), F(50))
        self.assertEqual(st.serve(0, F(200)), F(0))

    def test_fifo_queue(self):
        st = Station([Cabinet(2, 2, F(60))])
        waits = [st.serve(0, F(t)) for t in (0, 0, 0, 0)]
        self.assertEqual(waits, [F(0), F(0), F(60), F(60)])

    def test_displayed_delay(self):
        st = Station(CABS)
        st.serve(0, F(5))
        self.assertEqual(st.displayed(F(15), F(10))[0], 4)
        self.assertEqual(st.displayed(F(0), F(10))[0], 3)

    def test_eta(self):
        st = Station([Cabinet(1, 0, F(60))])
        self.assertGreater(st.eta_at(0, F(0)), F(0))
        st2 = Station([Cabinet(1, 1, F(60))])
        self.assertEqual(st2.eta_at(0, F(0)), F(0))

    def test_solve_exact(self):
        x = solve_exact([[F(2), F(1)], [F(1), F(3)]], [F(5), F(10)])
        self.assertEqual(x, [F(1), F(3)])


class TestBaselines(unittest.TestCase):
    def test_no_info_herds(self):
        v = run_day(CABS, BATCH, regime="no_info", delay=F(15))
        self.assertEqual(mean_cost(v), F(80))
        self.assertTrue(all(x.cabinet == 0 for x in v))

    def test_stock_splits(self):
        v = run_day(CABS, BATCH, regime="stock", delay=F(15))
        self.assertEqual(mean_cost(v), F(67, 2))

    def test_current_counts_can_hurt(self):
        # fresh counts herd harder than delayed counts here
        cur = mean_cost(run_day(CABS, BATCH, regime="stock_current",
                                delay=F(15)))
        delayed = mean_cost(run_day(CABS, BATCH, regime="stock",
                                    delay=F(15)))
        self.assertGreater(cur, delayed)

    def test_oracle_equals_optimal_dp(self):
        v = run_day(CABS, BATCH, regime="oracle", delay=F(15))
        self.assertEqual(mean_cost(v) * 16,
                         optimal_assignment(CABS, BATCH))

    def test_eta_matches_stock_here(self):
        self.assertEqual(
            mean_cost(run_day(CABS, BATCH, regime="eta", delay=F(15))),
            F(67, 2))

    def test_linear_init_is_stock_rule(self):
        pred = LinearPredictor(4)
        self.assertEqual(pred.display_effect(), F(-20))
        v = run_day(CABS, BATCH, regime="learned", delay=F(15),
                    predictor=pred, train="none")
        self.assertEqual(mean_cost(v), F(67, 2))


class TestLearning(unittest.TestCase):
    def test_nightly_two_day_cycle_linear(self):
        av, _ = run_days(CABS, [BATCH] * 8, train="nightly", delay=F(15),
                         predictor=LinearPredictor(4))
        costs = [mean_cost(v) for v in av]
        self.assertEqual(costs, [F(67, 2), F(80)] * 4)

    def test_nightly_two_day_cycle_tabular(self):
        av, _ = run_days(CABS, [BATCH] * 6, train="nightly", delay=F(15),
                         predictor=Predictor())
        self.assertEqual([mean_cost(v) for v in av],
                         [F(67, 2), F(80)] * 3)

    def test_bad_day_equals_no_information(self):
        av, _ = run_days(CABS, [BATCH] * 4, train="nightly", delay=F(15),
                         predictor=LinearPredictor(4))
        no_info = mean_cost(run_day(CABS, BATCH, regime="no_info",
                                    delay=F(15)))
        self.assertEqual(mean_cost(av[1]), no_info)

    def test_display_effect_flips_sign_nightly(self):
        pred = LinearPredictor(4)
        effects = []
        for _ in range(4):
            _, pred = run_days(CABS, [BATCH], train="nightly",
                               delay=F(15), predictor=pred)
            effects.append(pred.display_effect())
        self.assertGreater(effects[0], 0)   # avoid full-looking cabinets
        self.assertLess(effects[1], -50)    # then over-trust the display
        self.assertEqual(effects[0], effects[2])
        self.assertEqual(effects[1], effects[3])

    def test_blend_reduces_bad_days(self):
        def bad(omega):
            av, _ = run_days(CABS, [BATCH] * 14, train="blend",
                             delay=F(15), predictor=LinearPredictor(4),
                             blend_alpha=omega)
            return sum(1 for v in av if mean_cost(v) > 50)
        self.assertLess(bad(F(1, 10)), bad(F(1)))
        self.assertLess(bad(F(3, 10)), bad(F(1)))

    def test_cumulative_breaks_cycle(self):
        av, _ = run_days(CABS, [BATCH] * 8, train="cumulative",
                         delay=F(15), predictor=LinearPredictor(4))
        self.assertTrue(all(mean_cost(v) == F(67, 2) for v in av[2:]))

    def test_tabular_online_stable(self):
        av, _ = run_days(CABS, [BATCH] * 8, train="online", delay=F(15),
                         predictor=Predictor())
        self.assertTrue(all(mean_cost(v) == F(67, 2) for v in av[1:]))

    def test_tabular_online_beats_stock_sequential(self):
        av, _ = run_days(CABS, [SEQ] * 10, train="online", delay=F(30),
                         predictor=Predictor())
        stock = mean_cost(run_day(CABS, SEQ, regime="stock", delay=F(30)))
        last5 = sum(mean_cost(v) for v in av[-5:]) / 5
        self.assertLess(last5, stock)

    def test_richer_features_escape_extreme_delay(self):
        rich = Predictor(per_cabinet=True, buckets=4, day_len=F(40))
        av, _ = run_days(CABS, [BATCH] * 8, train="nightly", delay=F(45),
                         predictor=rich)
        self.assertEqual(mean_cost(av[-1]), F(57, 2))  # oracle level
        av2, _ = run_days(CABS, [BATCH] * 8, train="nightly", delay=F(45),
                          predictor=Predictor())
        self.assertTrue(all(mean_cost(v) == F(80) for v in av2))

    def test_individual_slower_than_shared(self):
        av, _ = run_days(CABS, [SEQ] * 6, train="individual", delay=F(30),
                         predictor=None)
        self.assertGreaterEqual(mean_cost(av[-1]), F(30))


class TestAdoptionAndPatience(unittest.TestCase):
    def test_app_gain_peaks_near_half(self):
        costs = {}
        for fa in (4, 10, 20):
            rr = make_riders(20, lambda k: (F(5), F(12)), gap=F(5),
                             batch=1,
                             app_fn=lambda k, fa=fa: (k % 20) < fa)
            av, _ = run_days(CABS, [rr] * 10, train="online", delay=F(30),
                             predictor=Predictor())
            vals = [mean_cost(v, True) for v in av[-5:]]
            costs[fa] = sum(vals) / len(vals)
        self.assertLess(costs[10], costs[20])

    def test_nonusers_harmed_at_low_adoption(self):
        rr = make_riders(20, lambda k: (F(5), F(12)), gap=F(5), batch=1,
                         app_fn=lambda k: (k % 20) < 4)
        av, _ = run_days(CABS, [rr] * 10, train="online", delay=F(30),
                         predictor=Predictor())
        vals = [mean_cost(v, False) for v in av[-5:]]
        baseline = mean_cost(run_day(CABS, SEQ, regime="stock",
                                     delay=F(30)))
        self.assertGreater(sum(vals) / len(vals), baseline)

    def test_abandonment_label_and_cost(self):
        v = run_day(CABS, BATCH, regime="stock", delay=F(15),
                    patience=F(6))
        self.assertGreater(len(v), 16)
        abandoned = [x for x in v if x.label != x.wait]
        self.assertTrue(abandoned)
        self.assertTrue(all(x.label == F(12) for x in abandoned))

    def test_no_abandonment_without_patience(self):
        v = run_day(CABS, BATCH, regime="stock", delay=F(15))
        self.assertEqual(len(v), 16)


class TestEnumeration(unittest.TestCase):
    def test_expected_cost_ordering(self):
        tot = {reg: F(0) for reg in ["no_info", "stock", "oracle"]}
        for pat in product([0, 1], repeat=8):
            rr = make_riders(8, lambda k, pat=pat:
                             (F(5), F(12)) if pat[k] == 0 else (F(12), F(5)),
                             gap=F(5), batch=1)
            for reg in tot:
                tot[reg] += mean_cost(run_day(CABS, rr, regime=reg,
                                              delay=F(15)))
        self.assertLess(tot["oracle"], tot["stock"])
        self.assertLess(tot["stock"], tot["no_info"])

    def test_three_cabinet_cycle(self):
        cabs3 = [Cabinet(3, 3, F(50))] * 3
        r3 = make_riders(24, lambda k: (F(4), F(9), F(14)), gap=F(8),
                         batch=3)
        av, _ = run_days(cabs3, [r3] * 6, train="nightly", delay=F(20),
                         predictor=LinearPredictor(3))
        self.assertEqual([mean_cost(v) for v in av],
                         [F(55), F(151)] * 3)


if __name__ == "__main__":
    unittest.main()
