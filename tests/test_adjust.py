"""今節F・今節ST の補正（yosou.adjust / adj_group / build_rows の f_now）。外には触らない

  python -m unittest discover -s tests
"""
import itertools
import os
import sys
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import yosou as Y   # noqa: E402


def combos_from(p1):
    """1着 p1、2着・3着は残りの艇から p1 に比例して選ぶ 120組（cascade と同じ形、確率の大きい順）"""
    out = []
    for a, b, c in itertools.permutations(range(6), 3):
        r2 = 1.0 - p1[a]
        r3 = r2 - p1[b]
        out.append((f"{a+1}-{b+1}-{c+1}", p1[a] * p1[b] / r2 * p1[c] / r3))
    out.sort(key=lambda z: -z[1])
    return out


def lanes(**kw):
    """6艇ぶんの行。kw は {艇番: {項目: 値}}"""
    out = []
    for i in range(1, 7):
        x = {"lane": i, "f_count": 0, "st_setsu": 0.16, "nruns": 3, "f_now": False}
        x.update(kw.get(f"l{i}", {}))
        out.append(x)
    return out


P1 = np.array([0.45, 0.18, 0.13, 0.11, 0.08, 0.05])


class TestGroup(unittest.TestCase):
    def test_order(self):
        g = Y.adj_group
        self.assertEqual(g({"f_now": True, "f_count": 2, "st_setsu": 0.30, "nruns": 3}), "F2")
        self.assertEqual(g({"f_now": True, "f_count": 1, "st_setsu": 0.10, "nruns": 3}), "F1")
        self.assertEqual(g({"f_now": True, "f_count": None}), "F1")
        self.assertEqual(g({"f_now": False, "st_setsu": 0.22, "nruns": 2}), "ST遅")
        self.assertEqual(g({"st_setsu": 0.13, "nruns": 2}), "ST速")
        self.assertIsNone(g({"st_setsu": 0.30, "nruns": 1}))       # 1走だけでは決めない
        self.assertIsNone(g({"st_setsu": None, "nruns": 4}))
        self.assertIsNone(g({"st_setsu": 0.17, "nruns": 4}))
        self.assertIsNone(g({}))                                     # 初日


class NoCalib(unittest.TestCase):
    """1着確率の当て直し（§43b、いつも掛かる）を外して、ほかの補正だけを見る"""
    def setUp(self):
        p = mock.patch.object(Y, "CALIB_K", (1.0,) * 7)
        p.start()
        self.addCleanup(p.stop)


class TestAdjust(NoCalib):
    def test_no_group_unchanged(self):
        cb = combos_from(P1)
        p1, p2m, p3m, out, g = Y.adjust(cb, lanes())
        self.assertEqual(g, [None] * 6)
        self.assertEqual([c for c, _ in out], [c for c, _ in cb])
        np.testing.assert_allclose([v for _, v in out], [v for _, v in cb], rtol=1e-12)
        np.testing.assert_allclose(p1, P1, rtol=1e-9)
        np.testing.assert_allclose(p2m.sum(), 1.0)
        np.testing.assert_allclose(p3m.sum(), 1.0)

    def test_f2_lowered(self):
        cb = combos_from(P1)
        before = {c: v for c, v in cb}
        p1, p2m, p3m, out, g = Y.adjust(cb, lanes(l6={"f_now": True, "f_count": 2}))
        self.assertEqual(g[5], "F2")
        self.assertAlmostEqual(sum(v for _, v in out), 1.0)
        self.assertLess(p1[5], P1[5] * 0.5)                          # 1着の係数 0.350
        b3 = sum(v for c, v in cb if "6" in c)
        a3 = sum(v for c, v in out if "6" in c)
        self.assertLess(a3, b3)                                      # 3着内も下がる
        # 6号艇を含まない組どうしの比は変わらない
        after = {c: v for c, v in out}
        self.assertAlmostEqual(after["1-2-3"] / after["2-1-3"], before["1-2-3"] / before["2-1-3"])
        # 確率の大きい順に並べ直してある
        vs = [v for _, v in out]
        self.assertEqual(vs, sorted(vs, reverse=True))

    def test_marginals(self):
        cb = combos_from(P1)
        p1, p2m, p3m, out, g = Y.adjust(cb, lanes(l1={"st_setsu": 0.25}, l3={"st_setsu": 0.11}))
        self.assertEqual(g[0], "ST遅")
        self.assertEqual(g[2], "ST速")
        e1, e2, e3 = np.zeros(6), np.zeros(6), np.zeros(6)
        for c, v in out:
            a, b, d = (int(t) - 1 for t in c.split("-"))
            e1[a] += v
            e2[b] += v
            e3[d] += v
        np.testing.assert_allclose(p1, e1)
        np.testing.assert_allclose(p2m, e2)
        np.testing.assert_allclose(p3m, e3)
        np.testing.assert_allclose([p1.sum(), p2m.sum(), p3m.sum()], [1, 1, 1])
        self.assertLess(p1[0], P1[0])
        self.assertGreater(p1[2], P1[2])

    def test_lane_order_independent(self):
        """lanes の並びが艇番順でなくても、区分は艇番で当てる"""
        cb = combos_from(P1)
        L = lanes(l4={"f_now": True, "f_count": 1})
        a = Y.adjust(cb, L)
        b = Y.adjust(cb, list(reversed(L)))
        self.assertEqual(a[4], b[4])
        self.assertEqual(a[4][3], "F1")
        np.testing.assert_allclose(a[0], b[0])


class TestRedo(unittest.TestCase):
    """補正の前に作った当日の予想を作り直すか（redo_for_adj）"""
    NOW = Y.datetime(2026, 12, 18, 16, 30, tzinfo=Y.JST)

    def race(self, **kw):
        r = {"net": "17:00", "close": "17:01", "boats": [{"lane": i, "p": 0.1} for i in range(1, 7)],
             "shobu": False, "notified": False}
        r.update(kw)
        return r

    def test_redo(self):
        self.assertTrue(Y.redo_for_adj(self.race(), "20261218", self.NOW))
        # 勝負から外れて buy だけ残っているレースも作り直す（オッズは取り直す）
        self.assertTrue(Y.redo_for_adj(self.race(buy=[{"c": "1-2-3", "y": 100}], X=12000), "20261218", self.NOW))

    def test_keep(self):
        f = Y.redo_for_adj
        self.assertFalse(f(self.race(boats=[{"lane": 1, "adj": None}]), "20261218", self.NOW))  # 補正の後
        self.assertFalse(f(self.race(shobu=True), "20261218", self.NOW))
        self.assertFalse(f(self.race(notified=True), "20261218", self.NOW))
        self.assertFalse(f(self.race(notified_final=True), "20261218", self.NOW))
        self.assertFalse(f(self.race(result={"hit": "1-2-3"}), "20261218", self.NOW))
        self.assertFalse(f(self.race(net="16:30"), "20261218", self.NOW))       # 締切が過ぎた
        self.assertFalse(f(self.race(net=None, close=None), "20261218", self.NOW))
        self.assertFalse(f(self.race(), "20261217", self.NOW))                  # 別の日
        self.assertFalse(f(self.race(boats=[]), "20261218", self.NOW))


class TestWhy(unittest.TestCase):
    """画面の理由: 補正の行を先頭に入れる・F数はプラスに出さない"""
    W = [{"k": "全国勝率", "v": "6.07", "note": "", "d": 1},
         {"k": "フライング", "v": "F2", "note": "", "d": 1},
         {"k": "今節ST", "v": "0.24", "note": "", "d": -1},
         {"k": "級別", "v": "A2", "note": "", "d": 1}]

    def test_none(self):
        self.assertIs(Y.merge_why(self.W, Y.adj_reason({}, None)), self.W)

    def test_st(self):
        r = Y.adj_reason({"st_setsu": 0.24}, "ST遅")
        self.assertEqual((r["k"], r["v"], r["d"]), ("今節ST", "0.24", -1))
        w = Y.merge_why(self.W, r)
        self.assertEqual([z["k"] for z in w], ["今節ST", "全国勝率", "フライング"])
        r = Y.adj_reason({"st_setsu": 0.1}, "ST速")
        self.assertEqual((r["v"], r["d"]), ("0.10", 1))

    def test_f(self):
        r = Y.adj_reason({"f_count": 2.0}, "F2")
        self.assertEqual((r["k"], r["d"]), ("今節フライング", -1))
        self.assertIn("F2", r["note"])
        w = Y.merge_why(self.W, r)
        self.assertEqual([z["k"] for z in w], ["今節フライング", "全国勝率", "級別"])

    def test_explain_no_plus_f(self):
        """モデルが F数をプラスに見ても理由には出さない。マイナスなら出す"""
        L = [{"lane": i, "f_count": float(i % 3), "cls": "A1" if i == 1 else "B1"} for i in range(1, 7)]
        fi = {f: k for k, f in enumerate(["f_count", "is_f2", "has_f", "cls_val"])}
        for sign, want in ((1, False), (-1, True)):
            contrib = np.zeros((6, len(fi) + 1))
            contrib[:, fi["f_count"]] = 0.5 * sign
            out = Y.explain({"lanes": L}, contrib, fi)
            self.assertEqual(any(z["k"] == "フライング" for z in out[1]), want)


class TestForm(NoCalib):
    """中日の調子の補正（form_group / adjust の FORM / form_reason）"""
    def test_group(self):
        g = Y.form_group
        x = {"tok": 3.5, "n_win": 5.2}
        self.assertEqual(g(x, 3, 6), "不調")
        self.assertEqual(g(x, 4, 6), "不調")
        self.assertIsNone(g(x, 2, 6))                  # 2日目は中日でない
        self.assertIsNone(g(x, 5, 6))                  # 準優日
        self.assertIsNone(g(x, 6, 6))                  # 最終日
        self.assertIsNone(g(x, 3, 3))                  # 3日の節は対象外
        self.assertIsNone(g(x, None, None))
        self.assertEqual(g({"tok": 7.0, "n_win": 5.5}, 3, 5), "好調")
        self.assertIsNone(g({"tok": 6.0, "n_win": 5.5}, 3, 5))
        self.assertIsNone(g({"tok": None, "n_win": 5.5}, 3, 6))
        self.assertIsNone(g({"tok": 2.0, "n_win": 5.5, "f_now": True}, 3, 6))   # 今節Fは §40 で扱う

    def test_adjust(self):
        cb = combos_from(P1)
        p1, p2m, p3m, out, g = Y.adjust(cb, lanes(l2={"form": "不調"}, l5={"form": "好調"}))
        self.assertEqual(g, [None] * 6)                # §40 の区分は無い
        self.assertLess(p1[1], P1[1])
        self.assertGreater(p1[4], P1[4])
        self.assertAlmostEqual(sum(v for _, v in out), 1.0)
        # §40 と掛け算で重なる: ST遅 と 不調 なら ST遅 だけより下がる
        a = Y.adjust(cb, lanes(l2={"st_setsu": 0.25}))[0][1]
        b = Y.adjust(cb, lanes(l2={"st_setsu": 0.25, "form": "不調"}))[0][1]
        self.assertLess(b, a)

    def test_reason(self):
        self.assertIsNone(Y.form_reason({"form": None}))
        r = Y.form_reason({"form": "不調", "tok": 3.5, "n_win": 5.2})
        self.assertEqual((r["k"], r["v"], r["d"]), ("今節得点率", "3.50", -1))
        self.assertIn("-1.7", r["note"])
        r = Y.form_reason({"form": "好調", "tok": 7.0, "n_win": 5.5})
        self.assertEqual(r["d"], 1)
        W = [{"k": "今節得点率", "v": "3.50", "note": "", "d": 1},
             {"k": "全国勝率", "v": "5.20", "note": "", "d": 1},
             {"k": "今節ST", "v": "0.25", "note": "", "d": -1},
             {"k": "級別", "v": "A2", "note": "", "d": 1}]
        st = Y.adj_reason({"st_setsu": 0.25}, "ST遅")
        fr = Y.form_reason({"form": "不調", "tok": 3.5, "n_win": 5.2})
        w = Y.merge_why(W, [st, fr])
        self.assertEqual([z["k"] for z in w], ["今節ST", "今節得点率", "全国勝率"])
        self.assertEqual(w[1]["d"], -1)                # モデルの「▲今節得点率」は消える
        self.assertIs(Y.merge_why(W, [None, None]), W)

    def test_build_rows(self):
        x = {"lane": 1, "tokuten": 3.2, "n_win": 5.5, "n_runs": 4, "runs": [{"fin": 5}, {"fin": 6}]}
        page = {"races": [{"rno": 1, "lanes": [x]}], "day_no": 3, "n_days": 6}
        self.assertEqual(Y.build_rows(page, 14, {})[0]["lanes"][0]["form"], "不調")
        page["day_no"] = 2
        self.assertIsNone(Y.build_rows(page, 14, {})[0]["lanes"][0]["form"])


class TestShonichi(NoCalib):
    """初日の1号艇の補正"""
    def page(self, day_no, n_days):
        L = [{"lane": i, "tokuten": None, "n_win": 5.0} for i in range(1, 7)]
        return {"races": [{"rno": 1, "lanes": L}], "day_no": day_no, "n_days": n_days}

    def test_flag(self):
        L = Y.build_rows(self.page(1, 6), 14, {})[0]["lanes"]
        self.assertEqual([x["shonichi"] for x in L], [True] + [False] * 5)
        for dn, nd in ((2, 6), (1, 3), (None, None)):
            L = Y.build_rows(self.page(dn, nd), 14, {})[0]["lanes"]
            self.assertFalse(any(x["shonichi"] for x in L))

    def test_adjust(self):
        cb = combos_from(P1)
        p1, p2m, p3m, out, g = Y.adjust(cb, lanes(l1={"shonichi": True}))
        self.assertLess(p1[0], P1[0])
        self.assertAlmostEqual(sum(v for _, v in out), 1.0)
        r = Y.shonichi_reason({"shonichi": True})
        self.assertEqual((r["k"], r["d"]), ("初日の1号艇", -1))
        self.assertIsNone(Y.shonichi_reason({"shonichi": False}))


class TestSec43(NoCalib):
    """§43: 展示タイム・1着確率の当て直し・江戸川の1号艇"""
    def test_tenji_rank(self):
        self.assertEqual(Y.tenji_rank({1: 6.70, 2: 6.75, 3: 6.70, 4: 6.80, 5: 6.90, 6: 6.85}),
                         {1: 1, 3: 1, 2: 3, 4: 4, 6: 5, 5: 6})

    def test_parse_tenji(self):
        for name in ("beforeinfo_20261110_22_12.html", "beforeinfo_20261110_4_1.html"):
            with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as f:
                tj = Y.parse_tenji(f.read())
            self.assertEqual(sorted(tj), [1, 2, 3, 4, 5, 6])
            self.assertTrue(all(6.0 <= v <= 7.5 for v in tj.values()), tj)
        self.assertIsNone(Y.parse_tenji("<html></html>"))

    def test_tenji_adjust(self):
        cb = combos_from(P1)
        L = lanes(**{f"l{i}": {"trank": i, "tenji": 6.6 + i / 100} for i in range(1, 7)})
        p1, p2m, p3m, out, g = Y.adjust(cb, L)
        self.assertGreater(p1[0], P1[0])            # 展示1位は上げる
        self.assertLess(p1[5], P1[5])               # 展示6位は下げる
        self.assertAlmostEqual(sum(v for _, v in out), 1.0)
        self.assertEqual(Y.tenji_reason(L[0])["d"], 1)
        self.assertIsNone(Y.tenji_reason(L[2]))     # 3位は出さない
        self.assertEqual(Y.tenji_reason(L[5])["d"], -1)
        self.assertIsNone(Y.tenji_reason({"trank": None}))

    def test_edogawa(self):
        cb = combos_from(P1)
        a = Y.adjust(cb, lanes(), jcd=3)[0]
        b = Y.adjust(cb, lanes(), jcd=4)[0]
        self.assertLess(a[0], P1[0])
        np.testing.assert_allclose(b, P1, rtol=1e-9)

    def test_merge_dup(self):
        W = [{"k": "今節ST", "v": "0.15", "note": "", "d": 1}, {"k": "全国勝率", "v": "6.0", "note": "", "d": 1}]
        r = Y.tenji_reason({"trank": 1, "tenji": 6.70})
        self.assertEqual([z["k"] for z in Y.merge_why(W, [r])], ["展示タイム", "今節ST", "全国勝率"])


class TestCalib(unittest.TestCase):
    """§43b 1着確率の当て直し（本番の係数のまま）"""
    def test_calib(self):
        cb = combos_from(P1)                         # 1号艇 45%（35〜50%）、2号艇 18%（10〜20%）など
        p1, p2m, p3m, out, g = Y.adjust(cb, lanes())
        self.assertLess(p1[0], P1[0])               # 35〜50% は下げる（係数 0.865）
        self.assertGreater(p1[4], P1[4])            # 8%（5〜10%）は上げる（1.116）
        self.assertAlmostEqual(sum(v for _, v in out), 1.0)
        np.testing.assert_allclose([p1.sum(), p2m.sum(), p3m.sum()], [1, 1, 1])

    def test_strong(self):
        q = np.array([0.72, 0.10, 0.08, 0.05, 0.03, 0.02])
        p1 = Y.adjust(combos_from(q), lanes())[0]
        self.assertGreater(p1[0], q[0])             # 65%〜 は上げる（1.131）


class TestFNow(unittest.TestCase):
    def page(self, runs):
        x = {"lane": 1, "cls": "A1", "f_count": 2, "n_runs": len(runs), "st_setsu": 0.38,
             "runs": runs}
        return {"races": [{"rno": 1, "lanes": [x]}], "day_no": 4, "n_days": 6}

    def test_f_in_runs(self):
        rows = Y.build_rows(self.page([{"fin": "F"}, {"fin": 5}, {"fin": 3}]), 14, {})
        x = rows[0]["lanes"][0]
        self.assertTrue(x["f_now"])
        self.assertEqual(Y.adj_group(x), "F2")

    def test_no_f(self):
        rows = Y.build_rows(self.page([{"fin": 4}, {"fin": "L"}, {"fin": 6}]), 14, {})
        x = rows[0]["lanes"][0]
        self.assertFalse(x["f_now"])
        self.assertEqual(Y.adj_group(x), "ST遅")

    def test_no_runs(self):
        p = self.page([])
        del p["races"][0]["lanes"][0]["runs"]
        x = Y.build_rows(p, 14, {})[0]["lanes"][0]
        self.assertFalse(x["f_now"])


class TestSec51(unittest.TestCase):
    """§51 選手自身の見込みのスタート"""

    def test_gap(self):
        x = {"lane": 2, "c_st": 0.18, "st_setsu": 0.12, "nruns": 3, "f_count": 1, "f_now": False}
        want = (0.6578 * 0.18 + 0.0533 + 0.2013 * (0.12 - 0.18) + 0.0122 - 0.1627) * 100
        self.assertAlmostEqual(Y.st_gap(x), want)
        self.assertAlmostEqual(Y.st_gap(dict(x, f_now=True)), want + 2.81)
        self.assertAlmostEqual(Y.st_gap(dict(x, nruns=0)), want + 0.2013 * 6)        # 今節まだ走っていない
        self.assertAlmostEqual(Y.st_gap(dict(x, st_setsu=None)), want + 0.2013 * 6)
        self.assertLess(Y.st_gap(dict(x, nruns=5)), Y.st_gap(dict(x, nruns=1)))      # 走数が多いほど今節を重く見る
        self.assertAlmostEqual(Y.st_gap(dict(x, c_st=0.50, st_setsu=None)), Y.st_gap(dict(x, c_st=0.30, st_setsu=None)))
        for c in (None, 0, 0.0):                                                     # コース別がまだ出ていない
            self.assertIsNone(Y.st_gap(dict(x, c_st=c)))
            self.assertIsNone(Y.st_logk(dict(x, c_st=c)))

    def test_adjust(self):
        combos = [("-".join(map(str, c)), 1 / 120) for c in itertools.permutations(range(1, 7), 3)]
        lanes = [{"lane": i} for i in range(1, 7)]
        base = Y.adjust(combos, lanes)
        L = [dict(x, c_st={1: 0.12, 4: 0.22}.get(x["lane"])) for x in lanes]
        got = Y.adjust(combos, L)
        self.assertGreater(got[0][0], base[0][0])      # 速い1号艇は上がる
        self.assertLess(got[0][3], base[0][3])         # 遅い4号艇は下がる
        k = {"1": Y.st_logk(L[0]), "4": Y.st_logk(L[3])}
        ref = {c: v * np.exp(sum(k.get(t, (0, 0, 0))[i] for i, t in enumerate(c.split("-")))) for c, v in base[3]}
        s = sum(ref.values())
        for c, v in got[3]:
            self.assertAlmostEqual(v, ref[c] / s, places=9)
        self.assertAlmostEqual(sum(v for _, v in got[3]), 1.0)


class TestSec54(NoCalib):
    """§54: 風の補正"""
    def html(self, name):
        with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as f:
            return f.read()

    def test_parse_wind(self):
        self.assertEqual(Y.parse_wind(self.html("beforeinfo_20261110_22_12.html")), (5.0, 12))
        self.assertEqual(Y.parse_wind(self.html("beforeinfo_20261110_4_1.html")), (3.0, 15))
        self.assertIsNone(Y.parse_wind("<html></html>"))
        self.assertIsNone(Y.parse_wind('<div class="weather1_body"></div>'))

    def test_fetch(self):
        h = self.html("beforeinfo_20261110_22_12.html")

        class S:
            def __init__(self, text):
                self.text = text

            def get(self, *a, **k):
                if self.text is None:
                    raise Y.requests.RequestException("x")
                return self

            def raise_for_status(self):
                pass
        tj, w = Y.fetch_tenji(S(h), 22, 12, "20261110")
        self.assertEqual((len(tj), w), (6, (5.0, 12)))
        self.assertEqual(Y.fetch_tenji(S("<html></html>"), 22, 12, "20261110"), (None, None))
        self.assertEqual(Y.fetch_tenji(S(None), 22, 12, "20261110"), (None, None))

    def test_along(self):
        self.assertAlmostEqual(Y.wind_along((6.0, 5)), 6.0)       # 追い風
        self.assertAlmostEqual(Y.wind_along((6.0, 13)), -6.0)     # 向かい風
        self.assertAlmostEqual(Y.wind_along((6.0, 9)), 0.0)       # 横風
        self.assertEqual(Y.wind_along((0.0, 17)), 0.0)
        self.assertEqual(Y.wind_along((6.0, None)), 0.0)

    def test_adjust(self):
        cb = combos_from(P1)
        base = Y.adjust(cb, lanes())[0]
        np.testing.assert_allclose(Y.adjust(cb, lanes(), wind=None)[0], base)
        tail, head, calm = (Y.adjust(cb, lanes(), wind=w) for w in ((8.0, 5), (8.0, 13), (0.0, 17)))
        self.assertLess(tail[0][0], base[0])
        self.assertLess(head[0][0], base[0])
        self.assertGreater(calm[0][0], base[0])
        self.assertGreater(tail[0][1], head[0][1])                # 2号艇は追い風のほうが上
        for r in (tail, head, calm):
            self.assertAlmostEqual(sum(v for _, v in r[3]), 1.0)
        np.testing.assert_allclose(Y.adjust(cb, lanes(), wind=(10.0, None))[0], Y.adjust(cb, lanes(), wind=(15.0, None))[0])

    def test_reason(self):
        r = Y.wind_reason({"lane": 1}, (6.0, 13))
        self.assertEqual((r["k"], r["v"], r["d"]), ("風", "向かい風6m", -1))
        self.assertEqual(Y.wind_reason({"lane": 2}, (7.0, 5))["d"], 1)
        self.assertEqual(Y.wind_reason({"lane": 1}, (0.0, 17))["v"], "無風")
        self.assertIsNone(Y.wind_reason({"lane": 1}, (3.0, 9)))   # ほとんど動かない
        self.assertIsNone(Y.wind_reason({"lane": 1}, None))


class TestNotifyOff(unittest.TestCase):
    """v23 の勝負は通知しない（2027-01-01）。送らずに True を返し、印は今までどおり付く"""
    R = {"rno": 1, "close": "12:00", "net": "11:57", "X": 16000, "odds_at": "11:20",
         "buy": [{"c": "1-2-3", "o": 8.0, "y": 10000}]}

    def test_off(self):
        self.assertFalse(Y.NOTIFY_SEND)
        with mock.patch.object(Y.requests, "post") as post:
            for topic in ("t", ""):
                for final in (False, True):
                    self.assertTrue(Y.notify(topic, self.R, "大村", "", at=1, final=final))
            post.assert_not_called()

    def test_on(self):
        with mock.patch.object(Y, "NOTIFY_SEND", True), mock.patch.object(Y.requests, "post") as post:
            post.return_value.status_code = 200
            self.assertTrue(Y.notify("t", self.R, "大村", "", at=1, final=True))
            self.assertEqual(post.call_count, 1)
            self.assertFalse(Y.notify("", self.R, "大村", "", at=1, final=True))
            self.assertEqual(post.call_count, 1)


if __name__ == "__main__":
    unittest.main()


class TestMotor(unittest.TestCase):
    """モーター純度: 新しいほうのファイルを使う・純度なしで作った当日の予想を作り直す（redo_for_motor）"""
    NOW = Y.datetime(2026, 12, 21, 8, 0, tzinfo=Y.JST)

    def write(self, d, name, date, n):
        import json, os
        p = os.path.join(d, name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"date": date, "values": {str(4000 + i): 0.1 * i for i in range(n)}}, f)
        return p

    def test_newer_file(self):
        import tempfile
        today = Y.datetime.now(Y.JST).strftime("%Y%m%d")
        with tempfile.TemporaryDirectory() as d:
            old = self.write(d, "latest.json", "20261117", 900)      # GitHub の motor.py が作る古いもの
            new = self.write(d, "pc.json", today, 800)                # PC が写した新しいもの
            v, md = Y.fetch_motor((old, new))
            self.assertEqual((md, len(v)), (today, 800))
            v, md = Y.fetch_motor((old,))                             # 古いものしかない → 空欄
            self.assertEqual((v, md), ({}, None))
            v, md = Y.fetch_motor((d + "/none.json",))
            self.assertEqual((v, md), ({}, None))

    def race(self, **kw):
        r = {"net": "10:30", "close": "10:33", "boats": [{"lane": i, "p": 0.1, "adj": None} for i in range(1, 7)],
             "shobu": False, "notified": False}
        r.update(kw)
        return r

    def test_redo(self):
        f = Y.redo_for_motor
        with mock.patch.object(Y, "MOTOR_DATE", "20261221"):
            self.assertTrue(f(self.race(), "20261221", self.NOW))                     # 純度なし（古い記録）
            self.assertTrue(f(self.race(mp=None), "20261221", self.NOW))
            self.assertTrue(f(self.race(mp="20261220"), "20261221", self.NOW))       # 古い純度
            self.assertTrue(f(self.race(shobu=True, notified=True), "20261221", self.NOW))   # 保険だけ → 作り直す
            self.assertFalse(f(self.race(mp="20261221"), "20261221", self.NOW))      # 同じ純度
            self.assertFalse(f(self.race(notified_final=True), "20261221", self.NOW))
            self.assertFalse(f(self.race(result={"hit": "1-2-3"}), "20261221", self.NOW))
            self.assertFalse(f(self.race(tenji=True), "20261221", self.NOW))
            self.assertFalse(f(self.race(net="08:00"), "20261221", self.NOW))       # 締切が過ぎた
            self.assertFalse(f(self.race(), "20261220", self.NOW))                  # 別の日
            self.assertFalse(f(self.race(boats=[]), "20261221", self.NOW))
        with mock.patch.object(Y, "MOTOR_DATE", None):                              # いま純度が無い
            self.assertFalse(f(self.race(), "20261221", self.NOW))


class TestSec44(unittest.TestCase):
    """§44 前2節・今節（相手と枠を加味）"""
    B = [[5, 20261201, 20261206, 12, -2.0], [12, 20261210, 20261215, 10, 1.5], [5, 20261219, 20261220, 4, 1.0]]

    def test_lookup(self):
        # 最後の節（江戸川ではない 5場、12/19〜12/20）の続き: 今節 = 最後の節、前2節 = その前の2つ
        p2, n2, nw, nn = Y.form_lookup(self.B, 5, "20261221")
        self.assertEqual((n2, nn), (22, 4))
        self.assertAlmostEqual(p2, -0.5 / 22)
        self.assertAlmostEqual(nw, 0.25)
        # 別の場、または3日以上あいた → 今日が新しい節の初日。前2節 = 最後の2つ
        for j, d in ((6, "20261221"), (5, "20261224")):
            p2, n2, nw, nn = Y.form_lookup(self.B, j, d)
            self.assertEqual((n2, nn, nw), (14, 0, None))
            self.assertAlmostEqual(p2, 2.5 / 14)
        self.assertEqual(Y.form_lookup(None, 5, "20261221"), (None, 0, None, 0))

    def test_groups(self):
        racers = {"4001": [[5, 20261201, 20261206, 6, -1.0], [12, 20261210, 20261215, 6, -0.5],
                           [5, 20261219, 20261220, 3, 0.9]],
                  "4002": [[5, 20261219, 20261220, 2, -1.0]]}
        with mock.patch.object(Y, "RACERS", racers):
            g2, p2, gn, nw = Y.form2_groups({"toban": 4001}, 5, "20261221")
            self.assertEqual((g2, gn), ("不調", "好調"))            # −0.125 ≤ −0.107 / 0.30 ≥ 0.215
            self.assertEqual(Y.form2_groups({"toban": 4002}, 5, "20261221")[0::2], (None, None))   # 走数が足りない
            self.assertEqual(Y.form2_groups({"toban": 9999}, 5, "20261221")[0::2], (None, None))
            x = {"p2g": g2, "p2r": p2, "nowg": gn, "nowr": nw}
            r = Y.form2_reason(x)
            self.assertEqual([z["d"] for z in r], [-1, 1])
            self.assertEqual(r[0]["k"], "前2節(相手と枠を加味)")

    def test_adjust(self):
        combos = [("-".join(map(str, c)), 1 / 120) for c in itertools.permutations(range(1, 7), 3)]
        lanes = [{"lane": i} for i in range(1, 7)]
        base = Y.adjust(combos, lanes)[0]
        up = [dict(x, nowg="好調" if x["lane"] == 3 else None, p2g="不調" if x["lane"] == 5 else None) for x in lanes]
        p1 = Y.adjust(combos, up)[0]
        self.assertGreater(p1[4] / base[4], 1.0)       # 前2節の不調の1着は 1.029（2着・3着が下がるので相対的に上がる）
        out = dict(Y.adjust(combos, up)[3])
        ref = {c: v * np.prod([(Y.NOWK["好調"][k] if int(t) == 3 else 1) * (Y.P2K["不調"][k] if int(t) == 5 else 1)
                              for k, t in enumerate(c.split("-"))]) for c, v in Y.adjust(combos, lanes)[3]}
        s = sum(ref.values())
        for c in ref:
            self.assertAlmostEqual(out[c], ref[c] / s, places=9)   # §43 までの後に掛けて合計1に戻す（検証と同じ）

    def test_fetch(self):
        import json, tempfile
        today = Y.datetime(2026, 12, 21).date()
        with tempfile.TemporaryDirectory() as d:
            p = d + "/latest.json"
            for doc, want in (({"date": "20261220", "cover": 400, "racers": {"1": []}}, "20261220"),
                              ({"date": "20261217", "cover": 400, "racers": {"1": []}}, None),   # 古い
                              ({"date": "20261220", "cover": 10, "racers": {"1": []}}, None)):   # 取り戻しの途中
                with open(p, "w") as f:
                    json.dump(doc, f)
                self.assertEqual(Y.fetch_form(p, today)[1], want)
            self.assertEqual(Y.fetch_form(d + "/none.json", today), ({}, None))

    def test_redo(self):
        now = Y.datetime(2026, 12, 21, 8, 0, tzinfo=Y.JST)
        r = {"net": "10:30", "boats": [{"lane": 1}], "mp": "20261221", "fm": "20261219"}
        with mock.patch.object(Y, "MOTOR_DATE", "20261221"), mock.patch.object(Y, "FORM_DATE", "20261220"):
            self.assertTrue(Y.redo_for_motor(r, "20261221", now))                    # 前節の成績が新しくなった
            self.assertFalse(Y.redo_for_motor(dict(r, fm="20261220"), "20261221", now))
        with mock.patch.object(Y, "MOTOR_DATE", "20261221"), mock.patch.object(Y, "FORM_DATE", None):
            self.assertFalse(Y.redo_for_motor(r, "20261221", now))                   # いま前節の成績が無い


class TestSec48(unittest.TestCase):
    """§48 スロー・ダッシュ別の得意（過去1年）"""
    REC = {"4001": [50, 5.0, 40, -4.0],      # スロー +0.10・ダッシュ −0.10
           "4002": [29, 5.0, 40, -4.0]}      # スローの走数が足りない

    def test_values(self):
        with mock.patch.object(Y, "SDREC", self.REC):
            for lane, want in ((1, (0.1, -0.1)), (3, (0.1, -0.1)), (4, (-0.1, 0.1)), (6, (-0.1, 0.1))):
                np.testing.assert_allclose(Y.sd_values({"toban": 4001, "lane": lane}), want)   # (同じ起こし, 違う起こし)
            self.assertIsNone(Y.sd_values({"toban": 4002, "lane": 1}))
            self.assertIsNone(Y.sd_values({"toban": 9999, "lane": 1}))

    def test_adjust(self):
        combos = [("-".join(map(str, c)), 1 / 120) for c in itertools.permutations(range(1, 7), 3)]
        lanes = [{"lane": i} for i in range(1, 7)]
        base = Y.adjust(combos, lanes)
        L = [dict(x, sd={2: (0.1, -0.1), 5: (-0.1, 0.1)}.get(x["lane"])) for x in lanes]
        got = Y.adjust(combos, L)
        self.assertGreater(got[0][1], base[0][1])      # スローが得意な2号艇は上がる
        self.assertLess(got[0][4], base[0][4])         # スローが得意（ダッシュが苦手）な5号艇は下がる
        k2 = [Y.SD_SAME[k] * (0.1 + 0.0041) + Y.SD_OTHER[k] * (-0.1 - 0.0209) for k in range(3)]
        k5 = [Y.SD_SAME[k] * (-0.1 - 0.0149) + Y.SD_OTHER[k] * (0.1 + 0.0107) for k in range(3)]
        ref = {c: v * np.exp(sum({"2": k2, "5": k5}.get(t, (0, 0, 0))[k] for k, t in enumerate(c.split("-")))) for c, v in base[3]}
        s = sum(ref.values())
        for c, v in got[3]:
            self.assertAlmostEqual(v, ref[c] / s, places=9)
        self.assertAlmostEqual(sum(v for _, v in got[3]), 1.0)

    def test_reason(self):
        r = Y.sd_reason({"lane": 5, "sd": (-0.1, 0.1)})
        self.assertEqual((r["v"], r["d"]), ("スローが得意", -1))
        self.assertIn("スロー+10・ダッシュ-10", r["note"])
        self.assertEqual(Y.sd_reason({"lane": 2, "sd": (0.1, -0.1)})["d"], 1)
        self.assertIsNone(Y.sd_reason({"lane": 2, "sd": (0.05, 0.0)}))     # 差が小さい
        self.assertIsNone(Y.sd_reason({"lane": 2, "sd": None}))

    def test_fetch(self):
        import json, tempfile
        with tempfile.TemporaryDirectory() as d:
            p = d + "/latest.json"
            for doc, n in (({"sd": self.REC, "sd_days": 364}, 2), ({"sd": self.REC, "sd_days": 40}, 0), ({"racers": {}}, 0)):
                with open(p, "w") as f:
                    json.dump(doc, f)
                with mock.patch.object(Y, "FORM_DATE", "20261227"):
                    self.assertEqual(len(Y.fetch_sd(p)), n)
                with mock.patch.object(Y, "FORM_DATE", None):               # form が古くて使えない日は使わない
                    self.assertEqual(Y.fetch_sd(p), {})
