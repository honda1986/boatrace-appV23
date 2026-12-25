"""3連単オッズの読み取り（parse_odds3t）。外には触らない

  python -m unittest discover -s tests
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import yosou as Y   # noqa: E402


def page(odds, cls="oddsPoint"):
    """公式の odds3t と同じ並び（20行×1着6ブロック。2着は4行ごと、艇番のセルも混ざる）の表を作る。
    odds は組番 → 表示する文字"""
    trs = []
    for r in range(20):
        tds = []
        for first in range(1, 7):
            others = [b for b in range(1, 7) if b != first]
            sec = others[r // 4]
            thi = [b for b in others if b != sec][r % 4]
            if r % 4 == 0:
                tds.append(f'<td class="is-fs14" rowspan="4">{sec}</td>')
            tds.append(f'<td class="is-fs14">{thi}</td><td class="{cls}">{odds[f"{first}-{sec}-{thi}"]}</td>')
        trs.append("<tr>" + "".join(tds) + "</tr>")
    return "<table><tr><td>別の表</td></tr></table><table>" + "".join(trs) + "</table>"


class TestOdds3t(unittest.TestCase):
    def setUp(self):
        self.od = {c: f"{5 + i * 0.7:.1f}" for i, c in enumerate(Y.COMBOS)}

    def check(self, html):
        got = Y.parse_odds3t(html)
        self.assertIsNotNone(got)
        for i, c in enumerate(Y.COMBOS):
            self.assertAlmostEqual(got[i], float(self.od[c].replace(",", "")))

    def test_全部小数つき(self):
        self.check(page(self.od))

    def test_1000倍以上は小数点なしで出る(self):
        """前は1つでもあると None になり、勝負の候補のオッズが朝のまま更新されなかった（2026-12-24）"""
        self.od["6-5-4"], self.od["5-6-4"] = "1234", "10,480"
        self.check(page(self.od))

    def test_発売前の0はそのまま返す(self):
        """買い目に入る組が 0 なら make_buy が捨てる。前の読み方と同じ"""
        self.od["1-2-3"] = "0.0"
        od = Y.parse_odds3t(page(self.od))
        self.assertEqual(od[Y.CIX["1-2-3"]], 0.0)
        self.assertEqual(Y.make_buy([{"c": "1-2-3", "p": 0.2}], od), (None, None))

    def test_欠場があれば読まない(self):
        self.od["1-2-3"] = "欠場"
        self.assertIsNone(Y.parse_odds3t(page(self.od)))

    def test_クラスが無ければ数字の見た目から拾う(self):
        self.check(page(self.od, cls="x"))

    def test_表が無ければNone(self):
        self.assertIsNone(Y.parse_odds3t("<html><p>データがありません</p></html>"))


if __name__ == "__main__":
    unittest.main()
