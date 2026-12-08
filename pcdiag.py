#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pcdiag.py -- ★一時的なもの（2026-12-09）。PC の v24 が GitHub に書き込めていない原因を、v23 経由で見る

★原因は v24 の .git/index.lock の残り（11/29 01:23 から）。60分より古ければここで消す。

v24 の PC の心拍は 2026-11-23 07:04 で止まっているのに、同じ PC から v23 には15分ごとに push できている。
PC のログは GitHub に上がらないので、v23 が PC で回るときに、隣の v24 のフォルダ（..\\v24）の状態を
data.json の "pc_diag" に入れる（v23 は PC から push できているので届く）。

★公開リポジトリに載るので、ログの文字はそのまま載せない。載せるのは
  ・手を加えたファイルのうち、v24 のリポジトリにあるファイルの名前（どれも公開されている）
  ・rebase / merge の途中か、リモートとの差（数だけ）
  ・runner のログに決まった言葉が何回出たか（数だけ）
  原因が分かったら外す。
"""
import glob
import os
import re
import subprocess

V24 = os.path.join("..", "v24")
LOGS = os.path.join("..", "logs")
# runner.py / v23pc.py が出す決まった言葉 → 数えるだけ
PATTERNS = {
    "dirty": "データ以外に手を加えたファイル",
    "fetch_ng": "リモートを取れず",
    "push_ng": "push できず",
    "push_ng2": "push に失敗",
    "gh_running": "GitHub が予備運転中",
    "motor_old": "モーター純度が古すぎます",
    "auth": "authentication",
    "rejected": "rejected",
    "lock": "まだ動いています",
    "fail": "★失敗",
    "v23_push": "v23 を push しました",
    "no_change": "変更なし",
    "pushed": "push しました",
}


def _git(*args):
    try:
        p = subprocess.run(["git", "-C", V24, *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=30)
        return p.stdout or ""
    except Exception:
        return ""


def _tracked(paths):
    """v24 のリポジトリにあるファイルの名前だけ残す（公開されているもの）"""
    known = set(_git("ls-files").splitlines())
    return [p for p in paths if p in known]


def collect():
    """PC（隣に ..\\v24 がある Windows）のときだけ中身を返す。GitHub では None"""
    if os.name != "nt" or not os.path.isdir(os.path.join(V24, ".git")):
        return None
    d = {}
    st = [x for x in _git("status", "--porcelain").splitlines() if x and not x.startswith("??")]
    d["n_dirty"] = len(st)
    d["dirty"] = [(x[:2].strip(), p) for x, p in
                  zip(st, _tracked([x[3:].strip().strip('"').split(" -> ")[-1] for x in st]))][:15]
    g = os.path.join(V24, ".git")
    d["rebase"] = os.path.isdir(os.path.join(g, "rebase-merge")) or os.path.isdir(os.path.join(g, "rebase-apply"))
    d["merge"] = os.path.exists(os.path.join(g, "MERGE_HEAD"))
    ab = _git("rev-list", "--left-right", "--count", "HEAD...origin/main").split()
    d["ahead"], d["behind"] = (int(ab[0]), int(ab[1])) if len(ab) == 2 and all(x.isdigit() for x in ab) else (None, None)
    d["head_date"] = _git("log", "-1", "--format=%cd", "--date=iso").strip()[:25]
    d["origin_date"] = _git("log", "-1", "--format=%cd", "--date=iso", "origin/main").strip()[:25]
    # git の「作業中」の印が残っていないか（強制終了で残ると、取り込みも commit も黙って失敗する）
    import time
    locks = {}
    for f in ("index.lock", "HEAD.lock", "ORIG_HEAD.lock", "shallow.lock", "config.lock",
              os.path.join("refs", "heads", "main.lock"), os.path.join("refs", "remotes", "origin", "main.lock")):
        p = os.path.join(g, f)
        if os.path.exists(p):
            locks[f.replace(os.sep, "/")] = round((time.time() - os.path.getmtime(p)) / 60)
    d["locks"] = locks                                  # {名前: 何分前からあるか}
    # ★index.lock が60分より古ければ消す（2026-12-09）。PC のタスクは10分で切られるので、
    #   それより古い印は強制終了の残りで、git が使っているものではない。
    #   11/29 01:23 から残っていて、v24 の取り込み・commit がずっと黙って失敗していた
    lk = os.path.join(g, "index.lock")
    if os.path.exists(lk) and time.time() - os.path.getmtime(lk) > 60 * 60:
        try:
            os.remove(lk)
            d["removed_lock"] = True
        except OSError as e:
            d["removed_lock"] = type(e).__name__
    d["branch"] = _git("rev-parse", "--abbrev-ref", "HEAD").strip()[:30]
    # 害の無い書き込みを1回ためして、失敗の種類だけ見る（メッセージの本文は載せない）
    try:
        p = subprocess.run(["git", "-C", V24, "update-index", "-q", "--refresh"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=60)
        err = (p.stderr or "").lower()
        kinds = [k for k, w in (("index.lock", "index.lock"), ("permission", "permission denied"),
                                ("unlink", "unable to unlink"), ("invalid_path", "invalid path"),
                                ("too_long", "too long"), ("corrupt", "corrupt"), ("bad_object", "bad object"),
                                ("needs_merge", "needs merge"), ("needs_update", "needs update"))
                 if w in err]
        d["write_test"] = {"code": p.returncode, "kinds": kinds}
    except Exception as e:
        d["write_test"] = {"err": type(e).__name__}
    logs = sorted(glob.glob(os.path.join(LOGS, "yosou_*.log")))
    if logs:
        name = os.path.basename(logs[-1])
        d["log"] = name if re.fullmatch(r"yosou_\d{8}\.log", name) else "?"
        try:
            with open(logs[-1], encoding="utf-8", errors="replace") as f:
                text = f.read()
            d["log_counts"] = {k: text.count(v) for k, v in PATTERNS.items()}
        except OSError:
            d["log_counts"] = None
    return d
