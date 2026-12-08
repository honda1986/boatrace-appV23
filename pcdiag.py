#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pcdiag.py -- ★一時的なもの（2026-12-09）。PC の v24 が GitHub に書き込めていない原因を、v23 経由で見る

v24 の PC の心拍は 2026-11-23 07:04 で止まっているのに、同じ PC から v23 には15分ごとに push できている。
PC のログは GitHub に上がらないので、v23 が PC で回るときに、隣の v24 のフォルダ（..\\v24）の状態と
runner のログの「★」の行を data.json の "pc_diag" に入れる（v23 は PC から push できているので届く）。

★公開リポジトリに載るので、個人のフォルダ名・URL・トークンらしい文字列は消す。原因が分かったら外す。
"""
import glob
import os
import re
import subprocess

V24 = os.path.join("..", "v24")
LOGS = os.path.join("..", "logs")


def _git(*args):
    try:
        p = subprocess.run(["git", "-C", V24, *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=30)
        return (p.stdout or "") + (p.stderr or "")
    except Exception as e:
        return f"git 失敗: {type(e).__name__}"


def _clean(s):
    s = re.sub(r"[A-Za-z]:[\\/](?:Users|users)[\\/][^\\/\s]+", "<HOME>", s)
    s = re.sub(r"https?://\S+", "<URL>", s)
    s = re.sub(r"(gh[pousr]_|github_pat_)\w+", "<TOKEN>", s)
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<MAIL>", s)
    return s.strip()[:220]


def collect():
    """PC（隣に ..\\v24 がある）のときだけ中身を返す。GitHub では None"""
    if os.name != "nt" or not os.path.isdir(os.path.join(V24, ".git")):
        return None
    d = {}
    st = [x for x in _git("status", "--porcelain").splitlines() if x and not x.startswith("??")]
    d["dirty"] = [_clean(x) for x in st[:15]]
    d["n_dirty"] = len(st)
    g = os.path.join(V24, ".git")
    d["rebase"] = os.path.isdir(os.path.join(g, "rebase-merge")) or os.path.isdir(os.path.join(g, "rebase-apply"))
    d["merge"] = os.path.exists(os.path.join(g, "MERGE_HEAD"))
    d["head"] = _clean(_git("log", "-1", "--format=%h %cd %s", "--date=iso"))
    d["origin"] = _clean(_git("log", "-1", "--format=%h %cd", "--date=iso", "origin/main"))
    d["ahead_behind"] = _clean(_git("rev-list", "--left-right", "--count", "HEAD...origin/main"))
    logs = sorted(glob.glob(os.path.join(LOGS, "yosou_*.log")))
    if logs:
        try:
            with open(logs[-1], encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
            bad = [x for x in lines if "★" in x or "push" in x.lower() or "取れず" in x]
            d["log"] = os.path.basename(logs[-1])
            d["log_bad"] = [_clean(x) for x in bad[-15:]]
        except OSError as e:
            d["log_err"] = type(e).__name__
    return d
