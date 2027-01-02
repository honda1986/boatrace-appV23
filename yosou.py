#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yosou.py -- 当日の全レースについて、各艇の1着確率を出す

■ 使う情報(レース当日の朝に確定しているもの)
  出走表: 枠番・級別・年齢・体重・F数・平均ST・全国勝率/2連率・当地勝率/2連率
  今節:   得点率・節内順位・節平均ST・走数
  コース別(直近6ヶ月): 1着率・3連率・ST
■ 使わない情報
  オッズ / 展示タイム / 進入コース

■ 正直な前提
  検証(34,018レース)での実力:
    このモデル 対数損失 1.2041 / 枠番だけ 1.4092 / 市場(オッズ) 約1.146
  オッズには勝てない。オッズが出る前に各艇の実力を眺めるための道具。
  較正は良好(予想2.5%→実測2.3%, 24.4%→23.8%, 45.1%→45.8%)。
  高確率帯だけ控えめに出るので、そこだけ補正する。

■ 出力
  yosou/data.json           … いまの日(アプリが読む。days/ の最新と同じ中身)
  yosou/days/YYYYMMDD.json  … 日別の保存。過去の日もここに残る
  yosou/history.json        … 日別の成績と収支の集計(history.py)
"""

import argparse
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import requests
from bs4 import BeautifulSoup

import history as H          # 日別の成績・収支の集計
import tokuten as TK          # ページ取得とパースを再利用
import officialpage as OP     # uchisankaku が空のときの代わり（公式の出走表）

VENUE = {1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
         7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
         13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
         19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村"}

JST = timezone(timedelta(hours=9))
BASE = "https://www.boatrace.jp/owpc/pc/race"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Accept-Language": "ja"}
NET_LEAD = 3                  # ネット投票は本場締切より3分早い

CARD = ["lane", "cls_val", "age", "weight", "f_count", "avg_st",
        "n_win", "n_2ren", "l_win", "l_2ren", "m_2ren", "b_2ren"]
SETSU = ["tok", "srank", "genten", "nruns", "st_setsu",
         "c_win", "c_ren3", "c_st"]
CLS = {"A1": 4, "A2": 3, "B1": 2, "B2": 1}

# 特徴量をまとめて「何が効いたか」を人に読める形にする
GROUP = [
    ("枠番", ["lane"], None, None),
    ("全国勝率", ["n_win", "n_win_dev", "n_win_rk", "n_2ren", "n_win_in"],
     "n_win", "{:.2f}"),
    ("当地勝率", ["l_win", "l_win_dev", "l_win_rk", "l_2ren"], "l_win", "{:.2f}"),
    ("モーター2連率", ["m_2ren", "m_2ren_dev", "m_2ren_rk", "b_2ren"],
     "m_2ren", "{:.0%}"),
    ("内側とのモーター差", ["m_2ren_in"], "m_2ren_in", "{:+.0%}"),
    ("今節得点率", ["tok", "tok_dev", "tok_rk", "srank", "tok_in"], "tok", "{:.2f}"),
    ("今節ST", ["st_setsu", "st_setsu_dev", "st_setsu_rk", "st_setsu_in"],
     "st_setsu", "{:.2f}"),
    ("コース別1着率", ["c_win", "c_win_dev", "c_win_rk"], "c_win", "{:.0f}%"),
    ("コース別3連率", ["c_ren3", "c_st", "avg_st", "avg_st_dev", "avg_st_rk", "avg_st_in"],
     "c_ren3", "{:.0f}%"),
    ("級別", ["cls_val", "cls_max", "cls_gap"], "cls_val", "cls"),
    ("フライング", ["f_count", "is_f2", "has_f"], "f_count", "F{:.0f}"),
]
# 根拠に出さないもの(数値を示せないので読めない)
HIDDEN = ["age", "weight", "f_count", "jcd", "rno", "day_no", "n_days",
          "is_final", "nruns", "genten"]
SMALL_IS_GOOD = {"今節ST"}

# 1着艇・2着艇との差を取る指標(yosou_train2.py と同じ順)
REL = ["n_win", "tok", "m_2ren", "avg_st", "st_setsu", "c_win", "mot_pure"]

# モーター純度(motor.py が Kファイルから作る)
MOTOR = {}
MOTOR_DATE = None        # 使っている純度の日付。純度なしなら None（レースの記録に "mp" として残す）
MOTOR_FILES = ("motor/latest.json", "motor/pc.json")


def _read_motor(path):
    try:
        j = json.load(open(path, encoding="utf-8"))
        return str(j.get("date") or ""), {str(k): float(x) for k, x in (j.get("values") or {}).items()}
    except Exception:
        return "", {}


def fetch_motor(paths=MOTOR_FILES):
    """(登録番号 -> モーター純度, その日付)。無ければ ({}, None)(欠損として扱われる)。
    ★motor/pc.json は PC で v24 が公式から作り直した純度（v24 の v23pc.py が写して commit する）。
      GitHub の夜の回は motor.py が止まった Kファイル（11/17）から作るので古い。2つのうち新しいほうを使う"""
    d, v = max((_read_motor(p) for p in paths), key=lambda dv: (dv[0], len(dv[1])))
    if not v or not d:
        print("モーター純度が取れません")
        return {}, None
    # ★古い純度は「欠測」ではなく「別のモーターの数字」になる（節が変わると選手は別のモーターに乗る）。
    #   3日より古ければ空欄にする（v24 と同じ。2026-12-17）
    try:
        age = (datetime.now(JST).date() - datetime.strptime(d, "%Y%m%d").date()).days
    except ValueError:
        print("モーター純度の日付が読めません {}".format(d))
        return {}, None
    if age > 3:
        print("★モーター純度が古い（{}、{}日前）ので空欄で予想します".format(d, age))
        return {}, None
    print("モーター純度 {} {}人".format(d, len(v)))
    return v, d


# 勝負レースの基準(34,018レースの検証で決めた絶対値)
#   上位8組の確率合計 >= 0.553  … 全体の約10%
#   実測: 上位8組を買って 的中率 67.6% / 回収率 81.9%
#         上位6組なら     的中率 約58% / 回収率 約82%
#   参考の閾値: 0.518=上位20% / 0.582=上位5% / 0.634=上位1%
SHOBU_TH = 0.553       # 上位8組の確率合計。全体の約10%
BUY_P = 0.05           # この確率以上の組を買う(実測: 上位8点固定より+3pt)
PAY_LO, PAY_HI = 15000, 20000   # 払戻(1万円換算)がこの範囲のときだけ勝負
BUDGET = 10000         # 配分の計算に使う予算(表示は割合)
# ★淡水の9場は勝負にしない(2026-10-26)。予想と買い目の試算は今まで通り出す。
#   過去レース(2025/05〜2026/10、約3,900件)で勝負を再現すると
#     淡水 78.7% / 汽水 84.7% / 海水 83.4%(回収率)
#   淡水だけ他より5.0pt低く、前半・後半とも低い。ランダムに9場を選んで
#   これだけ離れる確率は1%。v24 が帯から淡水を外したのと同じ向き。
#   ★場ごとの個別の差(唐津が良い・大村が悪い等)は偶然と区別できなかったので、
#     場を1つずつ選んで外すことはしない。
TANSUI = {1, 2, 5, 10, 11, 12, 13, 21, 23}   # 桐生 戸田 多摩川 三国 びわこ 住之江 尼崎 芦屋 唐津
NOTIFY_BEFORE = 5        # ネット締切の何分前に通知するか(ntfyの予約送信)
# 通知は2回送る。ntfyの予約はキャンセルできないため。
#   1回目(保険) … 見つけ次第すぐ予約。朝のオッズなので金額はあてにならない
#   2回目(本命) … 締切30分前ごろのオッズで予約し直す。こちらを使う
FINAL_LO, FINAL_HI = 22, 38   # 締切までこの分数のときが「本命」の予約どき
# ★v23 の勝負レースは通知しない（ユーザーの希望、2027-01-01。通知は v24 の買い目だけにする）。
#   送らないだけで、notified・notified_final の印は今までどおりの時刻に付ける。印は予想と買い目を
#   そこで固定する働きもしていて（redo_for_motor・展示の取り直し・淡水）、付けないと勝負の記録が前とつながらない。
#   通知を戻すときは True にする
NOTIFY_SEND = False
ODDS_MAX_AGE = 12        # オッズがこの分数より古ければ取り直す
ODDS_HORIZON = 24 * 60   # 締切までこの分数以内のレースのオッズを取る
                         # 朝の時点で全候補を取り、通知を予約できるようにする

# 較正の補正 (予想 → 実測)。学習時の検証結果から。
CAL = [(0.00, 0.05, 2.5, 2.3), (0.05, 0.10, 7.3, 6.6), (0.10, 0.15, 12.2, 11.7),
       (0.15, 0.20, 17.3, 16.9), (0.20, 0.30, 24.4, 23.8), (0.30, 0.40, 34.7, 33.8),
       (0.40, 0.50, 45.1, 45.8), (0.50, 0.70, 60.5, 63.8), (0.70, 1.01, 73.2, 78.6)]


def calibrate(p):
    for lo, hi, pred, act in CAL:
        if lo <= p < hi:
            return float(np.clip(p * (act / pred), 0.001, 0.995))
    return p


# ---------------------------------------------------------------- 出走表
def fetch_card(sess, jcd, date):
    """uchisankaku から1場12レース分をまとめて取る。
    開催していない場でも直近の節のページが返ることがあるので、
    日程タブに指定日が含まれているか(day_no が付くか)で必ず確かめる。"""
    html = TK.fetch(sess, jcd, date)
    page = TK.parse_page(html, date) if html else None
    if page and page.get("races") and page.get("day_no") is not None:
        return page
    # ★uchisankaku が空・取れないときは公式の出走表で同じ形を作る（2026-11-19、officialpage.py）。
    #   開催していない場は公式でも日程タブに指定日が無いので None になる
    return OP.fetch_venue(sess, jcd, date)


def parse_schedule(html):
    soup = BeautifulSoup(html, "html.parser")
    for tr in soup.find_all("tr"):
        if "締切予定時刻" not in tr.get_text():
            continue
        t = re.findall(r"\b(\d{1,2}:\d{2})\b", tr.get_text(" "))
        if len(t) >= 12:
            return t[:12]
    return None


def fetch_official(sess, jcd, date):
    """公式から締切予定時刻と、モーター/ボート2連率など出走表の数値を取る"""
    try:
        r = sess.get(f"{BASE}/racelist", params={"rno": 1, "jcd": f"{jcd:02d}",
                                                 "hd": date}, timeout=25)
        r.raise_for_status()
        r.encoding = "utf-8"
    except requests.RequestException:
        return None, {}
    sched = parse_schedule(r.text)
    return sched, {}


COMBOS = [f"{a}-{b}-{c}" for a in range(1, 7) for b in range(1, 7) if b != a
          for c in range(1, 7) if c not in (a, b)]
CIX = {c: i for i, c in enumerate(COMBOS)}


def place_odds3t(flat):
    """行の順に並んだ120個（20行×1着6ブロック）を組番に割り当てる"""
    out = [None] * 120
    for i, v in enumerate(flat):
        r, g = divmod(i, 6)
        first = g + 1
        others = [b for b in range(1, 7) if b != first]
        second = others[r // 4]
        third = [b for b in others if b != second][r % 4]
        out[CIX[f"{first}-{second}-{third}"]] = v
    return None if any(x is None for x in out) else out


def parse_odds3t(html):
    """3連単120点。1着ごとに6ブロック×20行。並び順から組番を復元する。
    ★オッズのセル（td.oddsPoint）をクラスで拾う。公式は1000倍以上を「1234」と小数点なしで出すので、
      小数点つきの数字だけを拾っていた前の読み方では、1000倍以上の組が1つでもあると全部捨てていた。
      勝負の候補（本命が堅いレース）はほとんどがそれで、朝のオッズのまま判定していた（2026-12-24 に見つけた）"""
    soup = BeautifulSoup(html, "html.parser")
    cells = [td.get_text(strip=True).replace(",", "") for td in soup.find_all("td")
             if any("oddsPoint" in c for c in (td.get("class") or []))]
    if len(cells) == 120:
        if not all(re.fullmatch(r"\d+(\.\d+)?", x) for x in cells):
            return None                       # 欠場など、数字でないものがある
        return place_odds3t([float(x) for x in cells])
    # 予備: クラスで拾えないときは数字の見た目から（1000倍以上があると読めない）
    best, tb = 0, None
    for t in soup.find_all("table"):
        k = len(re.findall(r">\s*\d+\.\d\s*<", str(t)))
        if k > best:
            best, tb = k, t
    if tb is None:
        return None
    rows = []
    for tr in tb.find_all("tr"):
        v = [float(td.get_text(strip=True)) for td in tr.find_all("td")
             if re.fullmatch(r"\d+\.\d+", td.get_text(strip=True))]
        if len(v) == 6:
            rows.append(v)
    if len(rows) != 20:
        return None
    return place_odds3t([v for vals in rows for v in vals])


def fetch_odds3t(sess, jcd, rno, date):
    try:
        r = sess.get(f"{BASE}/odds3t",
                     params={"rno": rno, "jcd": f"{jcd:02d}", "hd": date},
                     timeout=25)
        r.raise_for_status()
        r.encoding = "utf-8"
        return parse_odds3t(r.text)
    except requests.RequestException:
        return None


def make_buy(combos, odds):
    """確率BUY_P以上の組を、払戻が均等になるよう配分する。
    戻り値: (買い目, 1万円あたりの払戻X) / 条件を満たさなければ None"""
    sel = [z for z in combos if z["p"] >= BUY_P]
    if not sel:
        return None, None
    od = []
    for z in sel:
        o = odds[CIX[z["c"]]] if odds else None
        if not o or o <= 0:
            return None, None
        od.append(o)
    od = np.array(od, dtype=float)
    inv = 1.0 / od
    X = BUDGET / inv.sum()
    w = inv / inv.sum()
    buy = [{"c": z["c"], "p": z["p"], "o": round(float(o), 1),
            "w": round(float(x), 4), "y": int(round(BUDGET * x / 100)) * 100}
           for z, o, x in zip(sel, od, w)]
    return buy, float(X)


def fetch_all_results(sess, date):
    """払戻金一覧(1ページ)から全場・全レースの3連単を取る。
    各行に raceresult?rno=&jcd= のリンクと ¥金額 が入っているので、
    そこから場・レース番号・払戻を拾い、直前のセルの3桁を組番とする。"""
    try:
        r = sess.get(f"{BASE}/pay", params={"hd": date}, timeout=25)
        r.raise_for_status()
        r.encoding = "utf-8"
    except requests.RequestException as e:
        print(f"  払戻一覧の取得に失敗 {type(e).__name__}")
        return {}
    soup = BeautifulSoup(r.text, "html.parser")
    out = {}
    for a in soup.find_all("a", href=re.compile(r"raceresult\?rno=")):
        t = a.get_text(strip=True)
        if not t.startswith("¥"):
            continue
        m = re.search(r"rno=(\d+)&jcd=(\d+)", a["href"])
        if not m:
            continue
        rno, jcd = int(m.group(1)), int(m.group(2))
        td = a.find_parent("td")
        combo = None
        if td:
            prev = td.find_previous_sibling("td")
            if prev:
                z = re.fullmatch(r"([1-6])([1-6])([1-6])", prev.get_text(strip=True))
                if z:
                    combo = f"{z.group(1)}-{z.group(2)}-{z.group(3)}"
        if not combo:
            continue
        row = a.find_parent("tr")
        henkan = bool(row and "返" in row.get_text())
        try:
            pay = int(t.lstrip("¥").replace(",", ""))
        except ValueError:
            continue
        out[(jcd, rno)] = {"hit": combo, "pay": pay, "henkan": henkan}
    return out


def mins_left(hhmm, now):
    """ネット締切まであと何分か。時刻が無ければ None"""
    if not hhmm:
        return None
    try:
        hh, mm = (int(z) for z in hhmm.split(":"))
    except ValueError:
        return None
    return (hh * 60 + mm) - (now.hour * 60 + now.minute)


def net_time(hhmm):
    hh, mm = (int(x) for x in hhmm.split(":"))
    t = datetime(2000, 1, 1, hh, mm) - timedelta(minutes=NET_LEAD)
    return t.strftime("%H:%M")


# ---------------------------------------------------------------- 特徴量
# ★今節F・今節ST の補正（v24 の band_howto.md §40、2026-12-18）。
#   v23 は今節フライングのある選手を高く見すぎていた。今節Fがあると今節得点率が空になり（uchisankaku も公式も。
#   学習データも同じ）初日の選手と同じに見えるうえ、F数はプラスに効いていた。今節ST も使っていなかった（効き 0%）。
#   過去レース（2025/06〜2026/11）の3着内 実際 / v23: 今節F・F2以上 19.6% / 30.5%、今節ST 0.22以上 約37% / 約39.5%。
#   3連単120組に選手の区分ごとの係数（1着・2着・3着）を掛けて合計1に戻す。係数は前半で決めて後半で確かめ
#   （区分の選手がいるレースの3連単の対数損失 −0.0016 [−0.0027, −0.0004]）、いまの値は全期間で決め直したもの。
#   区分は上から順（重ならない）。勝負の回収率は変わらない（前半 86.0→85.7%、後半 80.8→80.8%）
ADJ = {"F2": (0.350, 0.421, 0.733),    # 今節Fあり かつ F数 ≥ 2
       "F1": (0.658, 0.942, 0.870),    # 今節Fあり かつ F数 < 2
       "ST遅": (0.846, 0.882, 0.887),   # 今節2走以上で 今節ST ≥ 0.22
       "ST速": (1.132, 1.051, 1.029)}   # 今節2走以上で 今節ST ≤ 0.13
ADJ_ST_SLOW, ADJ_ST_FAST, ADJ_MIN_RUNS = 0.22, 0.13, 2
# ★中日の調子の補正（v24 の band_howto.md §42b、2026-12-18）。v23 は中日（3日目〜最終日の2日前、4日以上の節）に
#   今節の調子を軽く見ていた。今節得点率 − 全国勝率 が −1.5 以下（不調）の選手を高く、+1.5 以上（好調）の選手を低く見る。
#   §40 の補正の後に掛け算で重ねる（今節Fの選手には掛けない）。前半で決めて後半で確かめ（掛かるレースの3連単の
#   対数損失 −0.0032 [−0.0052, −0.0013]）、いまの値は全期間で決め直したもの。勝負の回収率は変わらない
FORM = {"不調": (0.829, 0.905, 0.867),   # 今節得点率 − 全国勝率 ≤ −1.5
        "好調": (1.101, 1.103, 1.038)}   # 今節得点率 − 全国勝率 ≥ +1.5
FORM_LO, FORM_HI = -1.5, 1.5
# ★初日の1号艇の補正（v24 の band_howto.md §42a、2026-12-18）。v23 は初日（4日以上の節）に1号艇を高く見る
#   （1着率 実際 52% / v23 56%）。事前登録の検証では1着は良くなったが3連単では良くなったと言えず不合格。
#   ユーザーの判断で入れた。係数は全期間で決めたもの（1着・2着・3着）
SHONICHI = (0.815, 0.961, 0.935)
# ★残っていたずれの補正（v24 の band_howto.md §43、2026-12-18）。3つとも前半で決めて後半で確かめて合格、値は全期間で決め直したもの。
#   43a 展示タイム: v23 は朝に予想するので展示を見ていなかった（3着内 展示1位 −3〜4ポイント、展示6位 +4ポイント）。
#       締切 TENJI_WIN 分前から直前情報を取り、展示タイムの順位（同じタイムは良い方の順位）で係数を掛けて作り直す
#       （後半の3連単の対数損失 −0.0133 [−0.0154, −0.0113]。これまでの補正でいちばん大きい）
#   43b 1着確率の当て直し: v23 の1着確率は 35〜65% で高すぎ、65%〜 で低すぎた（S字）。
#       §40・§42 の補正の後の1着確率で7つに分け、その艇が1着になる組に係数を掛ける（後半 −0.0012 [−0.0021, −0.0003]）
#   43c 江戸川の1号艇: 1着率 実際 46〜48% / v23 51%（江戸川のレースで後半 −0.0069 [−0.0109, −0.0026]）
TENJI = {1: (1.257, 1.156, 1.074), 2: (1.061, 1.095, 1.069), 3: (0.925, 0.987, 1.026),
         4: (0.877, 0.944, 0.982), 5: (0.804, 0.916, 0.951), 6: (0.703, 0.810, 0.878)}
TENJI_WIN = 40           # 締切（ネット）までこの分数以内なら直前情報を取る（展示はネット締切の10〜15分前に出る。§43-3）
CALIB_EDGES = (0.05, 0.10, 0.20, 0.35, 0.50, 0.65)
CALIB_K = (1.054, 1.116, 0.977, 0.908, 0.865, 0.932, 1.131)   # 〜5%・5〜10・10〜20・20〜35・35〜50・50〜65・65%〜
EDO_JCD, EDO1 = 3, (0.796, 0.939, 1.029)                       # 江戸川の1号艇（1着・2着・3着）
# ★前2節・今節の「相手と枠を加味した成績」（v24 の band_howto.md §44、2026-12-21）。
#   走ごとの 3着内（1か0）− 市場の3着内確率（確定3連単オッズから）を、前2節（今節より前の2つの節）と今節（前日まで）で平均する。
#   44b 前2節 6走以上・44c 今節 3走以上で、不調（下位15%）・好調（上位15%）に1着・2着・3着の係数を掛ける（§43 までの後に重ねる）。
#   事前登録の検証では、後半の3連単の対数損失 44b −0.00015・44c −0.00051 と良くなる向きだが区間が0をまたいで不合格。
#   ユーザーの判断（少しでも良くなるなら入れる）で入れた。係数は全期間で2つ一緒に決め直したもの。
#   材料は v24 の form.py が毎朝作る form/latest.json（v24 の v23pc.py が写して commit する）
FORM_FILE = "form/latest.json"
P2_LO, P2_HI, P2_MIN = -0.107, 0.117, 6
NOW_LO, NOW_HI, NOW_MIN = -0.190, 0.215, 3
P2K = {"不調": (1.029, 1.004, 0.989), "好調": (1.017, 1.048, 1.023)}
NOWK = {"不調": (0.912, 0.931, 0.953), "好調": (1.000, 1.041, 1.055)}
FORM_GAP = 2             # 同じ場でこの日数以内の間なら同じ節（form.py の GAP と同じ）
FORM_MAX_AGE = 2         # form の最後の日がこの日数より古ければ使わない（今節が抜けるため）
FORM_COVER_MIN = 60      # 切れ目なくそろっている日数がこれより短ければ使わない（前2節が抜けるため）
RACERS = {}
FORM_DATE = None         # 使っている form の日付。無ければ None（レースの記録に "fm" として残す）
# ★スロー・ダッシュ別の得意（v24 の band_howto.md §48、2026-12-28）。
#   過去1年の (3着内 − 進入コースの平均) を スロー（1〜3コース）・ダッシュ（4〜6コース）別に平均し、今日の枠と同じ起こしの値と
#   違う起こしの値（それぞれ全体の平均との差）に係数を掛けて exp する。§44 までの後に重ねる。両方30走以上の選手だけ。
#   前半で決めて後半で確かめて合格（後半の3連単の対数損失 −0.0028 [−0.0037, −0.0019]。勝負の回収率は変わらない）。
#   いまの値は全期間で決め直したもの（1着・2着・3着）
SD_SAME = (0.802, 0.650, 0.650)
SD_OTHER = (-0.255, -0.084, -0.143)
SD_MEAN = {"スロー": (-0.0041, 0.0209), "ダッシュ": (0.0149, -0.0107)}   # 今日の起こし → (同じ起こし, 違う起こし) の平均
SD_MIN = 30              # スロー・ダッシュそれぞれの走数がこれ以上の選手だけ
SD_DAYS_MIN = 330        # 材料の日数（365日のうち）がこれより少なければ使わない
SD_SHOW = 0.10           # 理由の行に出す、スローとダッシュの差（3着内率）
SDREC = {}
# ★選手自身の見込みのスタート（v24 の band_howto.md §51、2026-12-31）。
#   コース別ST・今節の平均ST（走数が多いほど重く）・F持ち・今節F・枠 から今日のSTを見込み、枠の平均との差（0.01秒が1）に
#   係数を掛けて exp する。§48 までの後に重ねる。コース別ST が無い艇はそのまま。
#   前半で決めて後半で確かめて合格（後半の3連単の対数損失 −0.0003 [−0.0005, −0.0001]。効きは小さい。勝負の回収率は 83.1 → 82.5% でほぼ同じ）。
#   隣の艇の見込みST（壁・へこみ）も試したが、後半で効かず入れていない。いまの値は全期間で決め直したもの
ST_CST = 0.6578
ST_NOW = ((1, 2, 0.1108), (3, 4, 0.2013), (5, 99, 0.2734))   # 今節の走数（から, まで）→ (今節ST − コース別ST) の重み
ST_F, ST_FNOW = 0.0122, 0.0281                               # F持ち（F数1以上）・今節F
ST_LANE = (0.0479, 0.0533, 0.0506, 0.0530, 0.0562, 0.0601)
ST_MEAN = (0.1514, 0.1627, 0.1577, 0.1622, 0.1674, 0.1800)
ST_K = (-0.0135, -0.0085, -0.0048)                           # 0.01秒遅いごとの、1着・2着・3着の係数の対数


def fetch_form(path=FORM_FILE, today=None):
    """(登録番号 -> 直近の節 [[場, 初日, 最終日, 走数, 合計], ...], その日付)。古い・欠けていれば ({}, None)"""
    try:
        j = json.load(open(path, encoding="utf-8"))
        d = str(j.get("date") or "")
        age = ((today or datetime.now(JST).date()) - datetime.strptime(d, "%Y%m%d").date()).days
    except Exception:
        print("前節・今節の成績が取れません")
        return {}, None
    if age > FORM_MAX_AGE or (j.get("cover") or 0) < FORM_COVER_MIN or not j.get("racers"):
        print("★前節・今節の成績が古いか欠けている（{}、{}日前、そろっている日数 {}）ので使いません".format(
            d, age, j.get("cover")))
        return {}, None
    print("前節・今節の成績 {} {}人".format(d, len(j["racers"])))
    return j["racers"], d


def fetch_sd(path=FORM_FILE):
    """登録番号 -> [スローの走数, 合計, ダッシュの走数, 合計]（§48）。form が使えない・材料が足りない・古い形の form なら {}"""
    if not FORM_DATE:
        return {}
    try:
        j = json.load(open(path, encoding="utf-8"))
    except Exception:
        return {}
    if (j.get("sd_days") or 0) < SD_DAYS_MIN or not j.get("sd"):
        print("★スロー・ダッシュ別の成績が無い・足りない（{}日）ので使いません".format(j.get("sd_days")))
        return {}
    return j["sd"]


def sd_values(x):
    """選手の (今日と同じ起こしの成績, 違う起こしの成績)。走数が足りなければ None"""
    v = SDREC.get(str(x.get("toban")))
    if not v or v[0] < SD_MIN or v[2] < SD_MIN:
        return None
    slow, dash = v[1] / v[0], v[3] / v[2]
    return (slow, dash) if int(x["lane"]) <= 3 else (dash, slow)


def sd_logk(x):
    """§48 の係数の対数（1着・2着・3着）。x["sd"] が無ければ None"""
    if not x.get("sd"):
        return None
    ms, mo = SD_MEAN["スロー" if int(x["lane"]) <= 3 else "ダッシュ"]
    a, b = x["sd"][0] - ms, x["sd"][1] - mo
    return [SD_SAME[k] * a + SD_OTHER[k] * b for k in range(3)]


def sd_reason(x):
    """スローとダッシュの差がはっきりした選手の理由の1行。無ければ None"""
    lk = sd_logk(x)
    if lk is None or abs(x["sd"][0] - x["sd"][1]) < SD_SHOW:
        return None
    slow, dash = x["sd"] if int(x["lane"]) <= 3 else x["sd"][::-1]
    up = sum(lk) > 0
    return {"k": "スロー・ダッシュ別(過去1年)", "v": f"{'スロー' if slow > dash else 'ダッシュ'}が得意",
            "note": f"3着内率のコース平均との差 スロー{slow*100:+.0f}・ダッシュ{dash*100:+.0f}ポイント・補正で{'上げた' if up else '下げた'}",
            "d": 1 if up else -1}


def st_gap(x):
    """見込みのST − 枠の平均（0.01秒が1。正なら遅い）。コース別ST が無ければ None（§51）"""
    c = x.get("c_st")
    if c is None or c <= 0:
        return None
    b, c = int(x["lane"]) - 1, min(max(float(c), 0.05), 0.30)
    e = ST_CST * c + ST_LANE[b]
    s, n = x.get("st_setsu"), x.get("nruns") or 0
    if s is not None:
        d = min(max(float(s), 0.02), 0.35) - c
        e += sum(w * d for lo, hi, w in ST_NOW if lo <= n <= hi)
    if (x.get("f_count") or 0) >= 1:
        e += ST_F
    if x.get("f_now"):
        e += ST_FNOW
    return (e - ST_MEAN[b]) * 100


def st_logk(x):
    """§51 の係数の対数（1着・2着・3着）。見込めなければ None"""
    z = st_gap(x)
    return None if z is None else [k * z for k in ST_K]


# ★風の補正（§54）。展示タイムと同じ直前情報のページの風速・風向で、着順 × 枠の係数を掛ける。
#   風が強いほど1号艇の1着が減り、強い追い風では2号艇の差しが増える。モデルは風を見ていない（7m以上で1号艇を約7ポイント高く見ていた）。
#   風速は WIND_CAP で頭打ちにして平均 WIND_MEAN を引く。追い風成分は 風速 × cos（追い風が正）。風が取れなければ掛けない
WIND_CAP, WIND_MEAN = 10, 2.81
WIND_V = ((-0.0488, -0.0099, 0.0104, 0.0229, -0.0011, 0.0265),       # 風速1mごとの係数の対数。1着（1〜6号艇）
          (-0.0138, -0.0012, 0.0087, 0.0020, 0.0037, 0.0007),       # 2着
          (-0.0059, 0.0035, -0.0051, -0.0050, 0.0069, 0.0056))       # 3着
WIND_A = ((0.0031, 0.0404, -0.0042, -0.0047, -0.0145, -0.0200),       # 追い風成分1mごと。1着
          (0.0110, 0.0298, 0.0059, -0.0017, -0.0206, -0.0244),
          (0.0063, 0.0173, -0.0040, -0.0058, -0.0080, -0.0059))
WIND_SHOW = 0.05         # 1着の係数がこれ以上動いた艇だけ、理由に風を出す


def wind_along(wind):
    """(風速, 矢印の番号) → 追い風成分（追い風が正、向かい風が負）。番号は 5 が追い風・13 が向かい風、17 は無風"""
    v, w = wind
    if w is None or not (1 <= int(w) <= 16):
        return 0.0
    return v * math.cos(math.radians((int(w) - 5) * 22.5))


def wind_logk(wind):
    """§54 の係数の対数 [着順][枠]。風が取れていなければ None"""
    if not wind or wind[0] is None:
        return None
    s, a = min(max(float(wind[0]), 0.0), WIND_CAP) - WIND_MEAN, wind_along(wind)
    return [[WIND_V[j][b] * s + WIND_A[j][b] * a for b in range(6)] for j in range(3)]


def wind_label(wind):
    """画面に出す風（例: 向かい風6m）"""
    v, a = wind[0], wind_along(wind)
    if v <= 0:
        return "無風"
    kind = "追い風" if a >= 0.7 * v else "向かい風" if a <= -0.7 * v else "横風" if wind[1] and 1 <= int(wind[1]) <= 16 else "風"
    return f"{kind}{v:.0f}m"


def wind_reason(x, wind):
    """風の補正の理由の1行。ほとんど動かない艇と、風が取れていないときは None"""
    k = wind_logk(wind)
    if k is None:
        return None
    d = math.exp(k[0][int(x["lane"]) - 1]) - 1
    if abs(d) < WIND_SHOW:
        return None
    return {"k": "風", "v": wind_label(wind), "note": f"補正で{'上げた' if d > 0 else '下げた'}", "d": 1 if d > 0 else -1}


def _dord(d):
    d = int(d)
    return datetime(d // 10000, d // 100 % 100, d % 100).toordinal()


def form_lookup(blocks, jcd, date):
    """直近の節と今日の場・日付 → (前2節の平均, 走数, 今節の平均, 走数)。
    最後の節が同じ場で FORM_GAP 日以内なら今節の続き（前2節はその前の2つ）、そうでなければ今日が新しい節の初日"""
    if not blocks:
        return None, 0, None, 0
    last = blocks[-1]
    gap = _dord(date) - _dord(last[2])
    if int(last[0]) == int(jcd) and 0 < gap <= FORM_GAP:
        cur, prev = last, blocks[-3:-1]
    else:
        cur, prev = None, blocks[-2:]
    n2 = sum(b[3] for b in prev)
    s2 = sum(b[4] for b in prev)
    return (s2 / n2 if n2 else None), n2, (cur[4] / cur[3] if cur and cur[3] else None), (cur[3] if cur else 0)


def form2_groups(x, jcd, date):
    """選手の前2節（44b）・今節（44c）の区分。(前2節の区分, 平均, 今節の区分, 平均)"""
    p2, n2, nw, nn = form_lookup(RACERS.get(str(x.get("toban"))), jcd, date)
    g2 = gn = None
    if p2 is not None and n2 >= P2_MIN:
        g2 = "不調" if p2 <= P2_LO else ("好調" if p2 >= P2_HI else None)
    if nw is not None and nn >= NOW_MIN:
        gn = "不調" if nw <= NOW_LO else ("好調" if nw >= NOW_HI else None)
    return g2, p2, gn, nw


def form2_reason(x):
    """前2節・今節の補正の理由（0〜2行）"""
    out = []
    for key, val, lab in (("p2g", "p2r", "前2節"), ("nowg", "nowr", "今節")):
        g = x.get(key)
        if g in ("不調", "好調"):
            up = g == "好調"
            out.append({"k": f"{lab}(相手と枠を加味)", "v": f"{x[val]:+.2f}",
                        "note": f"3着内が市場の見込みより{'多い' if up else '少ない'}({g})・補正で{'上げた' if up else '下げた'}",
                        "d": 1 if up else -1})
    return out


def adj_group(x):
    """選手の補正の区分（ADJ のキー）。当てはまらなければ None"""
    if x.get("f_now"):
        return "F2" if (x.get("f_count") or 0) >= 2 else "F1"
    st, nr = x.get("st_setsu"), x.get("nruns") or 0
    if st is not None and nr >= ADJ_MIN_RUNS:
        if st >= ADJ_ST_SLOW:
            return "ST遅"
        if st <= ADJ_ST_FAST:
            return "ST速"
    return None


def form_group(x, day_no, n_days):
    """中日の調子の区分（FORM のキー）。中日でない・今節Fあり・数字が無ければ None"""
    if not n_days or n_days < 4 or not day_no or not (3 <= day_no <= n_days - 2):
        return None
    if x.get("f_now") or x.get("tok") is None or x.get("n_win") is None:
        return None
    dif = x["tok"] - x["n_win"]
    if dif <= FORM_LO:
        return "不調"
    if dif >= FORM_HI:
        return "好調"
    return None


def tenji_rank(tj):
    """{艇番: 展示タイム} → {艇番: 順位}。速い順に1位。同じタイムは良い方の順位をそろって取る"""
    return {b: 1 + sum(1 for v in tj.values() if v < t) for b, t in tj.items()}


def fetch_tenji(sess, jcd, rno, date):
    """公式の直前情報から (展示タイム {艇番: 秒}, 風 (風速, 矢印の番号))。展示が6艇そろわなければ (None, None)、風が読めなければ風は None"""
    try:
        r = sess.get(f"{BASE}/beforeinfo", params={"rno": rno, "jcd": f"{jcd:02d}", "hd": date}, timeout=25)
        r.raise_for_status()
        r.encoding = "utf-8"
    except requests.RequestException:
        return None, None
    tj = parse_tenji(r.text)
    return tj, (parse_wind(r.text) if tj else None)


def parse_wind(html):
    """直前情報の (風速m, 水面の図の上での風の矢印の番号 1〜17)。風速が読めなければ None、向きだけ読めなければ番号は None"""
    box = BeautifulSoup(html, "html.parser").find("div", class_="weather1_body")
    if box is None:
        return None
    v = None
    for u in box.find_all("div", class_="weather1_bodyUnitLabel"):
        t, d = u.find(class_="weather1_bodyUnitLabelTitle"), u.find(class_="weather1_bodyUnitLabelData")
        if t and d and "風速" in t.get_text():
            m = re.search(r"\d+(?:\.\d+)?", TK.norm(d.get_text()))
            v = float(m.group()) if m else None
    if v is None:
        return None
    m = re.search(r"weather1_bodyUnitImage\s+is-wind(\d+)", str(box))
    return v, (int(m.group(1)) if m else None)


def parse_tenji(html):
    soup = BeautifulSoup(html, "html.parser")
    card = soup.find("table", class_=lambda c: c and "is-w748" in c)
    out = {}
    for tb in (card.find_all("tbody") if card else []):
        tr = tb.find("tr")
        tds = tr.find_all("td", recursive=False) if tr else []
        if not tds:
            continue
        lane = next((int(m.group(1)) for c in tds[0].get("class", [])
                     for m in [re.match(r"is-boatColor(\d)", c)] if m), None)
        if lane is None:
            t0 = tds[0].get_text(strip=True)
            lane = int(t0) if t0.isdigit() else None
        if lane is None or not (1 <= lane <= 6):
            continue
        for td in tds:
            t = TK.norm(td.get_text())
            if re.fullmatch(r"[4-9]\.\d{2}", t):
                out.setdefault(lane, float(t))
                break
    return out if len(out) == 6 else None


def adjust(combos, lanes, jcd=None, wind=None):
    """cascade の [(組, 確率)] に補正を掛ける → (1着, 2着, 3着の確率, 組, 区分)。
    §40 今節F・今節ST、§42 中日の調子・初日の1号艇、§43 1着確率の当て直し・江戸川の1号艇・展示タイム（trank があれば）、
    §44 前2節・今節の相手と枠を加味した成績（p2g・nowg があれば）、§48 スロー・ダッシュ別の得意（sd があれば）、
    §51 選手自身の見込みのスタート（コース別ST があれば）、§54 風（wind = (風速, 矢印の番号) があれば）"""
    wk = wind_logk(wind)
    g = [None] * 6
    fm = [None] * 6
    sh = [False] * 6
    tr = [None] * 6
    p2g, nwg = [None] * 6, [None] * 6
    slk = [None] * 6
    stk = [None] * 6
    for x in lanes:
        stk[int(x["lane"]) - 1] = st_logk(x)        # 見込みのスタート（§51）
        slk[int(x["lane"]) - 1] = sd_logk(x)        # スロー・ダッシュ別の得意（§48）
        p2g[int(x["lane"]) - 1] = x.get("p2g")      # 前2節（§44b。main で決める）
        nwg[int(x["lane"]) - 1] = x.get("nowg")     # 今節（§44c）
        g[int(x["lane"]) - 1] = adj_group(x)
        fm[int(x["lane"]) - 1] = x.get("form")      # 中日の調子（build_rows で決める）
        sh[int(x["lane"]) - 1] = bool(x.get("shonichi"))   # 初日の1号艇（build_rows で決める）
        tr[int(x["lane"]) - 1] = x.get("trank")     # 展示タイムの順位（直前情報が取れたときだけ）
    out = []
    for c, v in combos:
        k = 1.0
        for pos, t in enumerate(c.split("-")):
            grp, f = g[int(t) - 1], fm[int(t) - 1]
            if grp:
                k *= ADJ[grp][pos]
            if f:
                k *= FORM[f][pos]
            if sh[int(t) - 1]:
                k *= SHONICHI[pos]
        out.append((c, v * k))
    s = sum(v for _, v in out)
    out = [(c, v / s) for c, v in out]
    # §43b の区分は ここまでの1着確率で決める（検証と同じ）
    q1 = np.zeros(6)
    for c, v in out:
        q1[int(c[0]) - 1] += v
    cal = [CALIB_K[int(np.digitize(q1[b], CALIB_EDGES))] for b in range(6)]
    out2 = []
    for c, v in out:
        lane3 = [int(t) - 1 for t in c.split("-")]
        k = cal[lane3[0]]
        for pos, b in enumerate(lane3):
            if jcd == EDO_JCD and b == 0:
                k *= EDO1[pos]
            if tr[b] in TENJI:
                k *= TENJI[tr[b]][pos]
        out2.append((c, v * k))
    s = sum(v for _, v in out2)
    out = [(c, v / s) for c, v in out2]
    # §44 前2節・今節（相手と枠を加味）、§48 スロー・ダッシュ別、§51 見込みのスタート、§54 風。検証と同じく §43 までの後に掛ける
    if wk or any(z for z in p2g + nwg + slk + stk):
        out3 = []
        for c, v in out:
            k = 1.0
            for pos, t in enumerate(c.split("-")):
                b = int(t) - 1
                if p2g[b] in P2K:
                    k *= P2K[p2g[b]][pos]
                if nwg[b] in NOWK:
                    k *= NOWK[nwg[b]][pos]
                if slk[b]:
                    k *= math.exp(slk[b][pos])
                if stk[b]:
                    k *= math.exp(stk[b][pos])
                if wk:
                    k *= math.exp(wk[pos][b])
            out3.append((c, v * k))
        s = sum(v for _, v in out3)
        out = [(c, v / s) for c, v in out3]
    out.sort(key=lambda z: -z[1])
    p1, p2m, p3m = np.zeros(6), np.zeros(6), np.zeros(6)
    for c, v in out:
        a, b, d = (int(t) - 1 for t in c.split("-"))
        p1[a] += v
        p2m[b] += v
        p3m[d] += v
    return p1, p2m, p3m, out, g


def redo_for_adj(keep, date, now):
    """補正（ADJ）を入れる前に作った当日の予想を、作り直してよいか。
    作り直すのは まだ締切前・結果なし・勝負でない・通知していない レースだけ。
    勝負や通知の記録が食い違わないように、手を付けたレースはそのまま残す（2026-12-18 に入れた日の分のため）"""
    boats = keep.get("boats") or []
    if not boats or any("adj" in b for b in boats):
        return False                      # 補正の後に作った予想
    if date != now.strftime("%Y%m%d"):
        return False
    if keep.get("result") or keep.get("shobu") or keep.get("notified") or keep.get("notified_final"):
        return False
    left = mins_left(keep.get("net") or keep.get("close"), now)
    return left is not None and left >= 1


def redo_for_motor(keep, date, now):
    """モーター純度・前節の成績（§44）が無い・古いときに作った当日の予想を、いまのもので作り直してよいか。
    ★GitHub の夜の回（PC が止まる 0時すぎ）がその日の予想を純度なしで作り、PC はそれを一日中
      引き継いでいた（2026-12-21 に見つけた）。純度なしだと3連単の対数損失が +0.017 悪い（§44-3）。
      前節の成績も、夜の回では前日の分がまだ入っていない（朝 v24 が作り直す）。
    作り直すのは まだ締切前・結果なし・本命の通知を出していない・展示を入れていない レース。
    保険の通知と淡水の印は引き継ぐ（勝負はオッズを取り直して決め直す）"""
    if not keep.get("boats"):
        return False
    old_m = bool(MOTOR_DATE) and str(keep.get("mp") or "") < MOTOR_DATE
    old_f = bool(FORM_DATE) and str(keep.get("fm") or "") < FORM_DATE
    if not (old_m or old_f):
        return False                      # いまと同じか新しいもので作った
    if date != now.strftime("%Y%m%d"):
        return False
    if keep.get("result") or keep.get("notified_final") or keep.get("tenji"):
        return False
    left = mins_left(keep.get("net") or keep.get("close"), now)
    return left is not None and left >= 1


def adj_reason(x, grp):
    """補正（ADJ）を掛けた選手の理由の1行（画面の why と同じ形）。区分が無ければ None"""
    if grp in ("F2", "F1"):
        return {"k": "今節フライング", "v": "あり",
                "note": f"F{(x.get('f_count') or 0):.0f}・補正で下げた", "d": -1}
    st = x.get("st_setsu")
    if grp == "ST遅" and st is not None:
        return {"k": "今節ST", "v": f"{st:.2f}", "note": f"遅い({ADJ_ST_SLOW:.2f}以上)・補正で下げた", "d": -1}
    if grp == "ST速" and st is not None:
        return {"k": "今節ST", "v": f"{st:.2f}", "note": f"速い({ADJ_ST_FAST:.2f}以下)・補正で上げた", "d": 1}
    return None


def form_reason(x):
    """中日の調子の補正を掛けた選手の理由の1行。掛けていなければ None"""
    f = x.get("form")
    if f not in FORM:
        return None
    dif = x["tok"] - x["n_win"]
    return {"k": "今節得点率", "v": f"{x['tok']:.2f}",
            "note": f"全国勝率より{dif:+.1f}({f})・補正で{'下げた' if f == '不調' else '上げた'}",
            "d": -1 if f == "不調" else 1}


def shonichi_reason(x):
    """初日の1号艇の補正を掛けた選手の理由の1行。掛けていなければ None"""
    if not x.get("shonichi"):
        return None
    return {"k": "初日の1号艇", "v": None, "note": "v23は初日に1号艇を高く見やすい・補正で下げた", "d": -1}


def tenji_reason(x):
    """展示タイムの補正の理由の1行。3位と取れていないときは None"""
    rk, t = x.get("trank"), x.get("tenji")
    if rk not in TENJI or rk == 3 or t is None:
        return None
    up = rk <= 2
    return {"k": "展示タイム", "v": f"{t:.2f}", "note": f"{rk}位・補正で{'上げた' if up else '下げた'}",
            "d": 1 if up else -1}


WHY_DUP = {"今節ST": {"今節ST"}, "今節得点率": {"今節得点率"}, "今節フライング": {"フライング", "今節ST"}}


def merge_why(why, reasons):
    """補正の理由（1つか、いくつかのリスト）を先頭に入れて3行にする。同じ話のモデルの行は重ねない"""
    if isinstance(reasons, dict):
        reasons = [reasons]
    reasons = [r for r in (reasons or []) if r]
    if not reasons:
        return why
    dup = set()
    for r in reasons:
        dup |= WHY_DUP.get(r["k"], set())
    rest = [z for z in (why or []) if z["k"] not in dup]
    return (reasons + rest)[:3]


def build_rows(page, jcd, raw_entries):
    """1場ぶんの (レース, 艇) 行を作る。raw_entries は公式出走表からの補完用"""
    out = []
    for r in page["races"]:
        lanes = []
        for x in r["lanes"]:
            pct = lambda v: (v / 100.0) if v is not None else None
            lanes.append({
                "lane": x["lane"],
                "cls_val": CLS.get(x.get("cls")),
                "age": x.get("age"), "weight": x.get("weight"),
                "f_count": x.get("f_count"),
                "avg_st": x.get("c_st"),          # コース別STを平均STの代わりに
                "n_win": x.get("n_win"), "n_2ren": pct(x.get("n_2ren")),
                "l_win": x.get("l_win"), "l_2ren": pct(x.get("l_2ren")),
                "m_2ren": pct(x.get("m_2ren")), "b_2ren": None,
                "tok": x.get("tokuten"), "srank": x.get("rank"),
                "genten": x.get("genten"), "nruns": x.get("n_runs"),
                "st_setsu": x.get("st_setsu"), "c_win": x.get("c_win"),
                "c_ren3": x.get("c_ren3"), "c_st": x.get("c_st"),
                "name": x.get("name"), "cls": x.get("cls"),
                "toban": x.get("toban"),
                # ★今節の走にフライングがあるか（補正 ADJ の区分。runs は uchisankaku も公式も同じ形）
                "f_now": any(str(z.get("fin")) == "F" for z in (x.get("runs") or [])),
            })
        dn, nd = page.get("day_no"), page.get("n_days")
        for x in lanes:              # ★中日の調子（補正 FORM の区分）・初日の1号艇（補正 SHONICHI）
            x["form"] = form_group(x, dn, nd)
            x["shonichi"] = bool(dn == 1 and nd and nd >= 4 and int(x["lane"]) == 1)
        out.append({"rno": r["rno"], "name": r.get("name", ""),
                    "day_no": page.get("day_no"), "n_days": page.get("n_days"),
                    "jcd": jcd, "lanes": lanes})
    return out


def make_matrix(race, feats):
    """1レース6艇ぶんの特徴量行列"""
    L = race["lanes"]
    d = {}
    for c in CARD + SETSU:
        d[c] = np.array([x.get(c) if x.get(c) is not None else np.nan
                         for x in L], dtype=float)
    d["jcd"] = np.full(6, race["jcd"], dtype=float)
    d["rno"] = np.full(6, race["rno"], dtype=float)
    d["day_no"] = np.full(6, race.get("day_no") or np.nan, dtype=float)
    d["n_days"] = np.full(6, race.get("n_days") or np.nan, dtype=float)
    d["is_final"] = np.full(6, 1.0 if any(w in (race["name"] or "")
                                          for w in ("準優", "優勝", "選抜"))
                            else 0.0)
    d["mot_pure"] = np.array([MOTOR.get(str(x.get("toban")), np.nan)
                              for x in L], dtype=float)
    d["cls_max"] = np.full(6, np.nanmax(d["cls_val"]) if not np.all(np.isnan(d["cls_val"]))
                           else np.nan)
    d["cls_gap"] = d["cls_val"] - d["cls_max"]
    f = np.nan_to_num(d["f_count"], nan=0.0)
    d["is_f2"] = (f >= 2).astype(float)
    d["has_f"] = (f >= 1).astype(float)
    for c, big in (("n_win", True), ("tok", True), ("m_2ren", True),
                   ("avg_st", False), ("st_setsu", False)):
        v = d[c]
        z = np.full(6, np.nan)
        z[1:] = (v[1:] - v[:-1]) if big else (v[:-1] - v[1:])
        d[f"{c}_in"] = z
    for c in ("n_win", "l_win", "m_2ren", "c_win", "avg_st", "tok", "st_setsu"):
        v = d[c]
        d[f"{c}_dev"] = v - np.nanmean(v) if not np.all(np.isnan(v)) else np.full(6, np.nan)
        asc = c in ("avg_st", "st_setsu")
        order = np.argsort(v if asc else -v, kind="stable")
        rk = np.empty(6)
        rk[order] = np.arange(1, 7)
        rk[np.isnan(v)] = np.nan
        d[f"{c}_rk"] = rk
    return np.column_stack([d.get(f, np.full(6, np.nan)) for f in feats])


def explain(race, contrib, fi):
    """各艇について、確率を押し上げた/押し下げた要因の上位3つを作る。
    枠番は毎回いちばん大きくなるので除く(表を見れば分かる)。"""
    L = race["lanes"]
    vals = {}
    for _, cols, key, _fmt in GROUP:
        if key:
            vals[key] = [x.get(key) for x in L]

    out = []
    for i in range(len(L)):
        scored = []
        for name, cols, key, fmt in GROUP:
            if name == "枠番":
                continue
            c = sum(contrib[i][fi[f]] for f in cols if f in fi)
            if abs(c) < 1e-9:
                continue
            if name == "フライング" and c > 0:
                continue                      # ★F数はプラスに出さない（モデルの癖。v24 band_howto §41）
            note, shown = "", None
            if fmt == "cls":
                shown = L[i].get("cls")
                cs = [x.get("cls") for x in L if x.get("cls")]
                if shown and cs:
                    if len(set(cs)) == 1:
                        continue                    # 全員同じ級別なら出さない
                    rankv = CLS.get(shown, 0)
                    top = max(CLS.get(z, 0) for z in cs)
                    same = cs.count(shown)
                    if rankv == top:
                        note = "6艇で最上位" if same == 1 else f"最上位{same}人"
                    else:
                        above = sum(1 for z in cs if CLS.get(z, 0) > rankv)
                        note = f"上に{above}人"
                scored.append({"k": name, "c": float(c), "v": shown, "note": note})
                continue
            if key and vals.get(key):
                v = L[i].get(key)
                arr = [z for z in vals[key] if z is not None]
                if v is not None and arr and len(set(arr)) > 1:
                    small = name in SMALL_IS_GOOD
                    better = (lambda z: z < v) if small else (lambda z: z > v)
                    rk = 1 + sum(1 for z in arr if better(z))
                    mean = sum(arr) / len(arr)
                    if fmt == "{:.0%}":
                        shown = f"{v*100:.0f}%"
                        mn = f"{mean*100:.0f}%"
                    else:
                        shown = fmt.format(v)
                        mn = fmt.format(mean)
                    if rk == 1:
                        note = f"{len(arr)}艇で最{'速' if small else '高'}(平均{mn})"
                    elif rk >= len(arr):
                        note = f"{len(arr)}艇で最{'遅' if small else '低'}(平均{mn})"
                    else:
                        note = f"{rk}番目(平均{mn})"
                    # 数値の順位と評価の向きが食い違う場合は理由を添える
                    lo_rank = rk > len(arr) / 2
                    if c > 0 and lo_rank:
                        note += f"　{L[i]['lane']}コースなら十分"
                    elif c < 0 and not lo_rank:
                        note += f"　{L[i]['lane']}コースには物足りない"
            if key and shown is None:
                continue                      # 値を出せない項目は載せない
            scored.append({"k": name, "c": float(c), "v": shown, "note": note})
        scored.sort(key=lambda z: -abs(z["c"]))
        out.append([{"k": z["k"], "v": z["v"], "note": z["note"],
                     "d": 1 if z["c"] > 0 else -1} for z in scored[:3]])
    return out


def notify(topic, r, venue, app_url, at=None, final=False, rec=None):
    """at を渡すと ntfy の予約送信になる。朝のうちに全部登録できる。
    venue(場名) はレース側に持っていないので、呼び出し元から渡す。
    rec はこれまでの勝負レースの実績(history.record)。
    NOTIFY_SEND が False なら送らずに True を返す（呼び出し元は印だけ付ける）"""
    if not NOTIFY_SEND:
        return True
    if not topic:
        return False
    buy = r.get("buy") or []
    lines = [f"{z['c']}  {z['o']:.1f}倍  {z['y']:,}円" for z in buy]
    body = ("\n".join(lines) +
            f"\n計 {sum(z['y'] for z in buy):,}円 → 当たれば約{r.get('X', 0):,}円"
            f"\nオッズ {r.get('odds_at') or '—'} 時点"
            + ("" if final else "。締切30分前に本番の通知が届きます"))
    if rec:
        body += (f"\nこれまで{rec['n']}件 的中率{rec['hit_rate']:.0%}"
                 f" 回収率{rec['roi']:.0%}(実際の払戻で計算)")
    payload = {"topic": topic,
               "title": (("勝負" if final else "勝負(仮)")
                         + f" {venue} {r['rno']}R  "
                         + f"ネット{r.get('net') or r['close']}締切"),
               "message": body, "priority": 4, "tags": ["fire"]}
    if app_url:
        payload["click"] = app_url
    if at is not None:
        payload["delay"] = str(int(at))      # UNIX秒。この時刻に配信される
    try:
        rr = requests.post("https://ntfy.sh", json=payload, timeout=15)
        if rr.status_code >= 300:
            print(f"    ntfy応答 {rr.status_code}: {rr.text[:120]}")
        return rr.status_code < 300
    except requests.RequestException as e:
        print(f"    ntfy失敗 {type(e).__name__}")
        return False


def rel_row(base, p1, j, fixed, names):
    """1艇ぶんの特徴量を names の順に並べる。
    fixed = [1着のindex] または [1着, 2着]"""
    v = {c: base[c][j] for c in base}
    for k, f in enumerate(fixed):
        tag = ["w1", "w2"][k]
        v[f"{tag}_lanediff"] = float(j - f)
        v[f"{tag}_inside"] = 1.0 if j < f else 0.0
        v[f"{tag}_lane"] = float(f + 1)
        for c in REL:
            if c in base:
                a, b = base[c][j], base[c][f]
                v[f"{tag}_d_{c}"] = (a - b) if (a == a and b == b) else np.nan
        v[f"{tag}_p1"] = float(p1[f])
    return [v.get(nm, np.nan) for nm in names]


def cascade(base, p1, m2, m3, n2, n3):
    """1着確率から、2着・3着を条件付きで積み上げて120通りを作る"""
    pairs = [(a, b) for a in range(6) for b in range(6) if b != a]
    X2 = np.array([rel_row(base, p1, b, [a], n2) for a, b in pairs],
                  dtype=np.float64)
    r2 = m2.predict(X2)
    P2 = np.zeros((6, 6))
    for (a, b), v in zip(pairs, r2):
        P2[a, b] = max(v, 1e-9)
    P2 /= P2.sum(1, keepdims=True)

    tri = [(a, b, c) for a, b in pairs for c in range(6) if c not in (a, b)]
    X3 = np.array([rel_row(base, p1, c, [a, b], n3) for a, b, c in tri],
                  dtype=np.float64)
    r3 = m3.predict(X3)
    P3 = np.zeros((6, 6, 6))
    for (a, b, c), v in zip(tri, r3):
        P3[a, b, c] = max(v, 1e-9)
    for a, b in pairs:
        P3[a, b] /= P3[a, b].sum()

    p2m = np.zeros(6)                     # 2着になる確率
    p3m = np.zeros(6)                     # 3着になる確率
    combos = []
    for a, b, c in tri:
        pr = p1[a] * P2[a, b] * P3[a, b, c]
        combos.append((f"{a+1}-{b+1}-{c+1}", pr))
        p3m[c] += pr
    for a, b in pairs:
        p2m[b] += p1[a] * P2[a, b]
    combos.sort(key=lambda z: -z[1])
    return p2m, p3m, combos


# ---------------------------------------------------------------- 保存
def day_path(args, date):
    return os.path.join(args.days_dir, f"{date}.json")


def load_prev(args, date):
    """同じ日の前回の出力。days/ と data.json のうち更新の新しい方。
    (ふだんは同じ中身。食い違うのは days/ を入れた直後や、片方だけ書けたとき)"""
    best = {}
    for p in (day_path(args, date), args.out):
        try:
            with open(p, encoding="utf-8") as f:
                o = json.load(f)
        except (OSError, ValueError):
            continue
        if o.get("date") == date and (o.get("updated") or "") > (best.get("updated") or ""):
            best = o
    return best


def keep_last_day(args, date):
    """data.json が前の日のままなら、上書きする前に days/ へ残す。
    (days/ を使う前の data.json からの移行と、日付をまたいだときの保険)"""
    try:
        with open(args.out, encoding="utf-8") as f:
            o = json.load(f)
    except (OSError, ValueError):
        return
    d = o.get("date")
    if not d or d == date or not o.get("venues"):
        return
    dst = day_path(args, d)
    if os.path.exists(dst):
        return
    os.makedirs(args.days_dir, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{d} の予想を {dst} に残しました")
    H.build(args.days_dir, args.history, only=[d])


def save(args, data):
    """data.json と days/ の両方に同じ中身を書き、集計を更新する"""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    for p in (args.out, day_path(args, data["date"])):
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
    h = H.build(args.days_dir, args.history, only=[data["date"]])
    rec = H.record(h)
    if rec:
        print(f"勝負レース実績 {rec['n']}件 的中率{rec['hit_rate']:.1%} "
              f"回収率{rec['roi']:.1%}")


def load_record(args):
    try:
        with open(args.history, encoding="utf-8") as f:
            return H.record(json.load(f))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="yosou/data.json")
    ap.add_argument("--days-dir", dest="days_dir", default="yosou/days",
                    help="日別に保存する場所")
    ap.add_argument("--history", default="yosou/history.json",
                    help="成績と収支の集計")
    ap.add_argument("--model-dir", dest="model_dir", default="yosou_model")
    ap.add_argument("--date", default="", help="YYYYMMDD(空で本日)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--app-url", dest="app_url",
                    default="https://honda1986.github.io/boatrace-appV23/yosou/",
                    help="通知をタップしたときに開くURL")
    args = ap.parse_args()

    import lightgbm as lgb
    now = datetime.now(JST)
    date = args.date or now.strftime("%Y%m%d")
    F3 = json.load(open(f"{args.model_dir}/features3.json", encoding="utf-8"))
    feats, n2, n3 = F3["p1"], F3["p2"], F3["p3"]
    model = lgb.Booster(model_file=f"{args.model_dir}/lgb_p1.txt")
    m2 = lgb.Booster(model_file=f"{args.model_dir}/lgb_p2.txt")
    m3 = lgb.Booster(model_file=f"{args.model_dir}/lgb_p3.txt")
    print(f"{date} の予想を作ります "
          f"(1着{len(feats)} / 2着{len(n2)} / 3着{len(n3)}特徴量)")

    sess = requests.Session()
    sess.headers.update(UA)
    sess.mount("https://", requests.adapters.HTTPAdapter(
        pool_connections=8, pool_maxsize=8))
    global MOTOR, MOTOR_DATE, RACERS, FORM_DATE, SDREC
    MOTOR, MOTOR_DATE = fetch_motor()
    RACERS, FORM_DATE = fetch_form()
    SDREC = fetch_sd()
    keep_last_day(args, date)
    prev_doc = load_prev(args, date)
    rec = load_record(args)

    def no_races():
        """開催が無いとき。同じ日の予想が既にあるなら消さない(取得失敗の可能性)"""
        print("本日の開催はありません")
        if prev_doc.get("venues"):
            print("同じ日の前回の予想があるので、そのまま残します")
            return
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"date": date, "updated": now.strftime("%Y-%m-%d %H:%M"),
                       "venues": []}, f, ensure_ascii=False)

    # 1) 出走表(uchisankaku)を全場ぶん取る
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        pages = list(ex.map(lambda j: (j, fetch_card(sess, j, date)),
                            range(1, 25)))
    open_v = [(j, p) for j, p in pages if p]
    print(f"日付が一致した場 {len(open_v)}  {time.time()-t0:.0f}秒")
    if not open_v and not prev_doc.get("venues"):
        return no_races()

    # 2) 公式から締切予定時刻。前回の結果があれば使い回す(1場9秒かかるため)
    old_sched = {int(k): v for k, v in (prev_doc.get("sched") or {}).items()}
    need_s = [jp for jp in open_v if jp[0] not in old_sched]
    scheds = dict(old_sched)
    if need_s:
        print(f"締切時刻を取ります {len(need_s)}場")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            scheds.update(dict(ex.map(
                lambda jp: (jp[0], fetch_official(sess, jp[0], date)[0]), need_s)))
    else:
        print("締切時刻は前回の値を使います")
    dropped = [VENUE[j] for j, _ in open_v if not scheds.get(j)]
    open_v = [(j, p) for j, p in open_v if scheds.get(j)]
    if dropped:
        print(f"公式に締切時刻が無いので除外: {' '.join(dropped)}")
    print(f"開催確定 {len(open_v)}場")
    if not open_v and not prev_doc.get("venues"):
        return no_races()

    # 既に出した予想は上書きしない(今節成績が日中に更新されるため)
    prev = {}
    for v in prev_doc.get("venues", []):
        for r in v.get("races", []):
            prev[(v["jcd"], r["rno"])] = r
    if prev:
        print(f"前回の予想を引き継ぎます {len(prev)}レース")

    # 2.5) ★直前情報（展示タイム、§43a）。締切 TENJI_WIN 分前から、まだ展示を入れていないレースだけ取る。
    #      取れたレースは展示の補正を入れて作り直す（本命の通知を出したレースと結果の出たレースはそのまま）
    tenji = {}
    want = []
    if date == now.strftime("%Y%m%d"):
        for jcd, page in open_v:
            sc = scheds.get(jcd) or []
            for r in page.get("races", []):
                close = sc[r["rno"] - 1] if len(sc) >= r["rno"] else None
                left = mins_left(net_time(close) if close else None, now)
                k = prev.get((jcd, r["rno"])) or {}
                if left is None or not (1 <= left <= TENJI_WIN):
                    continue
                if k.get("tenji") or k.get("result") or k.get("notified_final"):
                    continue
                want.append((jcd, r["rno"]))
    if want:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            got = list(ex.map(lambda jr: fetch_tenji(sess, jr[0], jr[1], date), want))
        tenji = {jr: z for jr, z in zip(want, got) if z[0]}
        print(f"展示タイム {len(tenji)}/{len(want)}レース（締切{TENJI_WIN}分前から）・風 {sum(z[1] is not None for z in tenji.values())}レース")

    # 3) 予想
    venues = []
    n_motor = 0
    for jcd, page in open_v:
        sc = scheds.get(jcd)
        races = []
        for race in build_rows(page, jcd, {}):
            X = make_matrix(race, feats)
            raw = model.predict(X)
            p = raw / max(raw.sum(), 1e-9)
            p = np.array([calibrate(v) for v in p])
            p = p / p.sum()
            contrib = model.predict(X, pred_contrib=True)   # (6, 特徴量+1)
            fi = {f: i for i, f in enumerate(feats)}
            why = explain(race, contrib, fi)
            base = {c: X[:, fi[c]] for c in feats}
            p2m, p3m, combos = cascade(base, p, m2, m3, n2, n3)
            tj, wind = tenji.get((jcd, race["rno"])) or (None, None)   # 展示タイムと風（§54）
            if tj:                              # ★展示タイム（§43a）
                rk = tenji_rank(tj)
                for x in race["lanes"]:
                    x["tenji"], x["trank"] = tj.get(int(x["lane"])), rk.get(int(x["lane"]))
            for x in race["lanes"]:             # ★前2節・今節（相手と枠を加味、§44）
                x["p2g"], x["p2r"], x["nowg"], x["nowr"] = form2_groups(x, jcd, date)
                x["sd"] = sd_values(x)          # ★スロー・ダッシュ別の得意（§48）
            p, p2m, p3m, combos, grp = adjust(combos, race["lanes"], jcd, wind)   # ★補正（§40・§42・§43・§44・§48・§51・§54）
            keep = prev.get((jcd, race["rno"]))
            carry = None
            # 深夜など、コース別がまだ公開されていない時間に取った記録は
            # 全艇 cwin=0 になる。これを引き継ぐと一日中0のままになるので捨てる。
            if (keep and keep.get("boats") and not keep.get("result")
                    and not any(b.get("cwin") for b in keep["boats"])):
                keep = None
            if keep and keep.get("boats"):
                # 古い形式なら、あとから足した項目を補完する
                if "shobu" not in keep:
                    if keep.get("combos"):
                        s8 = sum(z["p"] for z in keep["combos"][:8])
                        keep["sum8"] = round(float(s8), 4)
                        keep["shobu"] = bool(s8 >= SHOBU_TH)
                        keep.setdefault("notified", False)
                    else:
                        keep = None          # combos が無い版は作り直す
                if keep and redo_for_adj(keep, date, now):
                    keep = None              # ★補正（ADJ）の前に作った予想は、まだ手を付けていなければ作り直す
                if keep and redo_for_motor(keep, date, now):
                    carry, keep = keep, None   # ★純度・前節の成績なしで作った予想を作り直す。通知の記録だけ引き継ぐ
                    n_motor += 1
                if keep and tj:
                    carry, keep = keep, None   # ★展示を入れて作り直す。通知の記録だけ引き継ぐ
                if keep:
                    races.append(keep)
                    continue
            close = sc[race["rno"] - 1] if sc and len(sc) >= race["rno"] else None
            boats = []
            for i, x in enumerate(race["lanes"]):
                boats.append({"lane": x["lane"], "name": x.get("name"),
                              "cls": x.get("cls"), "p": round(float(p[i]), 4),
                              "p2": round(float(p2m[i]), 4),
                              "p3": round(float(p3m[i]), 4),
                              "t2": round(float(p[i] + p2m[i]), 4),
                              "t3": round(float(p[i] + p2m[i] + p3m[i]), 4),
                              "tok": x.get("tok"), "srank": x.get("srank"),
                              "st": x.get("st_setsu"), "cwin": x.get("c_win"),
                              "nwin": x.get("n_win"), "lwin": x.get("l_win"),
                              "m2": x.get("m_2ren"),
                              "why": merge_why(why[i], [adj_reason(x, grp[int(x["lane"]) - 1]),
                                                        form_reason(x), shonichi_reason(x),
                                                        sd_reason(x), tenji_reason(x), wind_reason(x, wind), *form2_reason(x)]),
                              "adj": grp[int(x["lane"]) - 1], "form": x.get("form"),
                              "tenji": x.get("tenji"), "trank": x.get("trank"),
                              "p2g": x.get("p2g"), "nowg": x.get("nowg"),
                              "sd": [round(v, 3) for v in x["sd"]] if x.get("sd") else None})
            top = int(np.argmax(p))
            races.append({
                "rno": race["rno"], "name": race["name"],
                "close": close, "net": net_time(close) if close else None,
                "boats": boats,
                "p1": round(float(p[0]), 4),
                "top_lane": boats[top]["lane"], "top_p": round(float(p[top]), 4),
                "spread": round(float(p.max() - np.sort(p)[-2]), 4),
                "combos": [{"c": c, "p": round(float(v), 4)}
                           for c, v in combos[:8]],
                "combos_all": [{"c": c, "p": round(float(v), 4)}
                               for c, v in combos if v >= BUY_P],
                "sum8": round(float(sum(v for _, v in combos[:8])), 4),
                "cand": bool(sum(v for _, v in combos[:8]) >= SHOBU_TH),
                "shobu": False,          # オッズを見てから確定する
                "notified": False,
                "mp": MOTOR_DATE,        # 使ったモーター純度の日付（純度なしなら None。redo_for_motor が見る）
                "fm": FORM_DATE,         # 使った前節・今節の成績の日付（§44。無ければ None）
            })
            if tj:
                races[-1]["tenji"] = True     # 展示を入れた（次の回からはそのまま引き継ぐ）
                races[-1]["wind"] = list(wind) if wind else None   # 使った風（風速, 矢印の番号）
            if carry:                         # 展示で作り直したレースは、通知の記録を引き継ぐ（勝負はオッズを取り直して決め直す）
                for k in ("notified", "tansui"):
                    if k in carry:
                        races[-1][k] = carry[k]
        races.sort(key=lambda r: r["rno"])
        venues.append({"jcd": jcd, "venue": VENUE[jcd],
                       "day_no": page.get("day_no"), "n_days": page.get("n_days"),
                       "first": races[0]["net"] if races and races[0]["net"] else "99:99",
                       "races": races})
        print(f"  {VENUE[jcd]} {len(races)}R  "
              f"1号艇平均{np.mean([r['p1'] for r in races])*100:.0f}%", flush=True)

    # 今回の周回で出走表が取れなかった場は、前回の分をそのまま残す
    # (取得の失敗で、その日の結果や通知の記録が消えないように)
    got = {v["jcd"] for v in venues}
    for v in prev_doc.get("venues", []):
        if v.get("jcd") not in got and v.get("races"):
            venues.append(v)
            print(f"  {v.get('venue')} は取れなかったので前回の分を残します")

    if n_motor:
        print(f"モーター純度・前節の成績が無い・古いときの予想を作り直しました {n_motor}レース"
              f"（純度 {MOTOR_DATE}・前節 {FORM_DATE}）")

    # 4) 結果を入れる(払戻金一覧の1ページで全場ぶん)
    #    rank が無い古い記録は、保存済みの結果から補完する
    #    払戻(ret)は実際の払戻金で出す。以前はオッズ×金額だったので直す
    fixed = 0
    for v in venues:
        for r in v["races"]:
            res = r.get("result")
            buy = [z["c"] for z in (r.get("buy") or [])]
            if res and (("rank" not in res) or
                        (buy and not res.get("by_buy")) or
                        (buy and res.get("ret_by") != "pay")):
                cl = buy or [z["c"] for z in (r.get("combos") or [])]
                if not cl:
                    continue
                res["rank"] = cl.index(res["hit"]) + 1 if res["hit"] in cl else None
                res["n_combos"] = len(cl)
                res["by_buy"] = bool(buy)
                if buy:
                    res["cost"] = sum(q["y"] for q in r["buy"])
                    res["ret"] = 0
                    res["ret_by"] = "pay"
                    if res["hit"] in buy:
                        z = r["buy"][buy.index(res["hit"])]
                        res["ret"] = int(round(z["y"] * res["pay"] / 100))
                fixed += 1
    if fixed:
        print(f"古い結果 {fixed}件を補完しました")

    if any(not r.get("result") for v in venues for r in v["races"]):
        print("\n払戻金一覧から結果を取ります (1リクエスト)")
        rr = fetch_all_results(sess, date)
        print(f"  {len(rr)}レース分の払戻を取得")
        n_res = 0
        for v in venues:
            for r in v["races"]:
                if r.get("result") or (v["jcd"], r["rno"]) not in rr:
                    continue
                x = rr[(v["jcd"], r["rno"])]
                picks = sorted(r["boats"], key=lambda b: -b["p"])
                # 買い目があればそれで、無ければ上位8組で判定する
                buy = [z["c"] for z in (r.get("buy") or [])]
                cl = buy or [z["c"] for z in r.get("combos", [])]
                hr = cl.index(x["hit"]) + 1 if x["hit"] in cl else None
                ret = None
                if buy:
                    # 実際の払戻金(100円あたり)で計算する
                    ret = 0
                    if x["hit"] in buy:
                        z = r["buy"][buy.index(x["hit"])]
                        ret = int(round(z["y"] * x["pay"] / 100))
                r["result"] = {
                    "hit": x["hit"], "pay": x["pay"], "henkan": x["henkan"],
                    "won": int(x["hit"].split("-")[0]) == r["top_lane"],
                    "rank": hr, "n_combos": len(cl),
                    "by_buy": bool(buy), "ret": ret,
                    "ret_by": "pay" if buy else None,
                    "cost": sum(z["y"] for z in (r.get("buy") or [])) or None,
                    "order": [int(z) for z in x["hit"].split("-")],
                    "ranks": [next((i + 1 for i, b in enumerate(picks)
                                    if b["lane"] == int(z)), None)
                              for z in x["hit"].split("-")],
                }
                n_res += 1
        print(f"  {n_res}レースに結果を記録しました")

    # 4.5) 候補レースのオッズを取って、勝負レースを確定する
    #      条件: 確率5%以上の組を払戻均等で買ったとき、
    #            1万円あたりの払戻が 15,000〜20,000円
    #      オッズは締切が近づくほど動くので、古くなったら取り直す
    need_o = []
    for v in venues:
        for r in v["races"]:
            if not r.get("cand") or r.get("result"):
                continue
            left = mins_left(r.get("net") or r.get("close"), now)
            if left is None or left < 1 or left > ODDS_HORIZON:
                continue
            age = mins_left(r.get("odds_at"), now)
            # odds_at は取得時刻なので、経過分は -age になる
            fresh = (r.get("odds_at") and age is not None
                     and -age < ODDS_MAX_AGE)
            # 本命の予約どきは、多少新しくても必ず取り直す
            if fresh and not (FINAL_LO <= left <= FINAL_HI
                              and not r.get("notified_final")):
                continue
            need_o.append((v, r))
    if need_o:
        print(f"\n候補 {len(need_o)}レースのオッズを取ります "
              f"(締切{ODDS_HORIZON}分前以内 / {ODDS_MAX_AGE}分より古いもの)")
        t1 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            got = list(ex.map(
                lambda vr: fetch_odds3t(sess, vr[0]["jcd"], vr[1]["rno"], date),
                need_o))
        ok = fail = 0
        for (v, r), od in zip(need_o, got):
            if od is None:
                fail += 1
                continue
            allc = r.get("combos_all") or r["combos"]
            buy, X = make_buy(allc, od)
            if buy is None:
                continue
            was = r.get("shobu")
            r["X"] = round(X)
            r["buy"] = buy
            r["odds_at"] = now.strftime("%H:%M")
            ok_pay = PAY_LO <= X < PAY_HI
            # ★淡水は勝負にしない(TANSUI)。ただし通知をもう出したレースはそのまま。
            #   ntfy の予約は取り消せないので、外すと通知と記録が食い違う
            if v["jcd"] in TANSUI and not r.get("notified"):
                r["tansui"] = True
                ok_pay = False
            r["shobu"] = bool(ok_pay)
            if was is not None and was != r["shobu"]:
                print(f"    {v['venue']}{r['rno']}R  "
                      f"{'勝負に昇格' if r['shobu'] else '勝負から外れた'}"
                      f" (払戻 {X:,.0f}円)")
            ok += 1
        print(f"  取得 {ok}件 / 失敗 {fail}件  {time.time()-t1:.0f}秒")

    # 5) 勝負レースを ntfy に予約登録する(締切の5分前に届くよう指定)
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    sent = final_sent = skip = 0
    for v in venues:
        for r in v["races"]:
            if not r.get("shobu"):
                continue
            t = r.get("net") or r.get("close")
            if not t:
                continue
            left = mins_left(t, now)
            if left is None:
                continue
            hh, mm = (int(z) for z in t.split(":"))
            when = now.replace(hour=hh, minute=mm, second=0,
                               microsecond=0) - timedelta(minutes=NOTIFY_BEFORE)
            wait = (when - now).total_seconds() / 60

            # 2回目(本命): 締切30分前ごろ。新しいオッズで送り直す
            if FINAL_LO <= left <= FINAL_HI and not r.get("notified_final"):
                if wait >= 1 and notify(topic, r, v["venue"], args.app_url,
                                        at=when.timestamp(), final=True,
                                        rec=rec):
                    r["notified_final"] = True
                    r["notified"] = True
                    final_sent += 1
                    print(f"  本命 {v['venue']}{r['rno']}R  "
                          f"{when.strftime('%H:%M')} に配信 "
                          f"(オッズ {r.get('odds_at')} 時点)")
                continue

            # 1回目(保険): 見つけ次第すぐ。古いオッズでも取りこぼさないため
            if r.get("notified"):
                continue
            if wait < 1:
                r["notified"] = True      # もう間に合わない
                skip += 1
                continue
            if left <= FINAL_HI:
                continue                  # 本命の窓が近いので保険は送らない
            if notify(topic, r, v["venue"], args.app_url, at=when.timestamp(),
                      rec=rec):
                r["notified"] = True
                sent += 1
                print(f"  保険 {v['venue']}{r['rno']}R  "
                      f"{when.strftime('%H:%M')} に配信 ({t}締切)")
    ns = sum(1 for v in venues for r in v["races"] if r.get("shobu"))
    nf = sum(1 for v in venues for r in v["races"] if r.get("notified_final"))
    print(f"\n勝負レース {ns}件 / 保険 {sent}件 / 本命 {final_sent}件"
          f" (本命は累計{nf}件)"
          + ("" if NOTIFY_SEND else " ※通知は止めています（印だけ）")
          + (f" / 締切済み {skip}件" if skip else ""))

    venues.sort(key=lambda v: v["first"])
    data = {"date": date, "updated": now.strftime("%Y-%m-%d %H:%M"),
            "sched": {str(k): v for k, v in scheds.items() if v},
            "shobu_th": SHOBU_TH, "buy_p": BUY_P,
            "pay_lo": PAY_LO, "pay_hi": PAY_HI,
            "venues": venues,
            "note": "展示タイムと風は締切前に取れたレースだけ使っています。オッズ・進入コースは使っていません"}
    save(args, data)
    n = sum(len(v["races"]) for v in venues)
    print(f"\n{args.out} と {day_path(args, date)} を更新 ({len(venues)}場 {n}レース)")


if __name__ == "__main__":
    main()
