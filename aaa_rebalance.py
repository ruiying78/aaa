#!/usr/bin/env python3
"""
AAA + 듀얼모멘텀 50:50 자동 리밸런싱 (Portfolio Visualizer 방식)
 - 모멘텀: 6개월 총수익률(배당 포함), 상위 5종목
 - AAA(50%): 상위 5종목을 리스크패리티(공분산 기반 ERC 해찾기, 3개월 일별 수익률) 비중
 - 듀얼모멘텀(50%): 상위 5종목 각 20%, 6개월 수익률이 마이너스면 그 몫은 SGOV
 - 두 전략 비중을 합쳐 최종 매수 비중 산출 → 웹페이지(report.html)

설정은 config.json (투자금, 보유수량). 실행할 때 입력할 것은 없습니다.
  python aaa_rebalance.py              # 계산 + report.html 생성 + 브라우저로 열기
  python aaa_rebalance.py --no-open    # 브라우저 안 열기 (GitHub 자동화용)
  python aaa_rebalance.py --public     # 공개 페이지용 (투자금·보유수량 숨김)
"""
import argparse
import html
import io
import json
import math
import os
import webbrowser
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))

# ───────────── 전략 파라미터 ─────────────
UNIVERSE = ["SPY", "VGK", "EWJ", "EEM", "IYR", "GLD", "PDBC", "IEF", "TLT", "SGOV", "DBMF", "BITO"]
CASH = "SGOV"           # 듀얼모멘텀에서 마이너스 종목 대체
LOOKBACK = 6            # 모멘텀: 6개월 총수익률
TOP_N = 5
VOL_MONTHS = 3          # 변동성: 달력상 3개월 (실행일이 말일이면 그 달 포함, 아니면 직전 달까지)
MIX = {"AAA": 0.5, "DM": 0.5}
BAND = 0.03             # 계속 보유 종목: 현재 보유비중과 산출비중 차이가 3%p 미만이면 매매 생략 (차이는 SGOV로 흡수)
BTC = "BITO"
BTC_CAP = 0.10          # BITO 최대 비중 (계좌 전체 기준). 초과분은 SGOV. None이면 상한 없음


# ───────────── 데이터 ─────────────
def normalize_bito_split(prices):
    """Correct a missing 1-for-2 reverse split in the BITO price history."""
    if "BITO" not in prices:
        return prices

    effective = pd.Timestamp("2026-11-19")
    before = prices.index < effective
    if before.all() or not before.any():
        return prices

    previous_close = prices.loc[effective - pd.Timedelta(days=1), "BITO"]
    split_close = prices.loc[effective, "BITO"]
    ratio = split_close / previous_close
    # The provider may already have restated the pre-split prices.
    if 0.75 <= ratio <= 1.25:
        return prices
    if 1.5 <= ratio <= 2.5:
        adjusted = prices.copy()
        adjusted.loc[before, "BITO"] *= 2
        return adjusted
    raise ValueError(f"Cannot verify BITO split adjustment: price ratio {ratio:.4f}")


def load_prices(tickers, start):
    """(배당조정 종가, 실제 종가, 출처)"""
    try:
        import time
        import yfinance as yf
        adj = raw = None
        for k in range(4):  # 일부 종목 다운로드 실패(캐시 잠금 등) 시 재시도
            df = yf.download(tickers, start=start, auto_adjust=False, progress=False, threads=False)
            adj, raw = df["Adj Close"].reindex(columns=tickers), df["Close"].reindex(columns=tickers)
            miss = [t for t in tickers if adj[t].dropna().empty]
            if not miss:
                break
            print(f"다운로드 누락 {miss} → 재시도 {k + 1}")
            time.sleep(5)
        if adj is None or any(adj[t].dropna().empty for t in tickers):
            raise ValueError("일부 종목 데이터 없음")
        return normalize_bito_split(adj.sort_index()), raw.sort_index(), "Yahoo"
    except Exception as e:
        print(f"Yahoo 실패({e}) → stooq 시도")
    closes = {}
    for t in tickers:
        r = requests.get("https://stooq.com/q/d/l/", params={"s": f"{t.lower()}.us", "i": "d",
                         "d1": start.strftime("%Y%m%d"), "d2": date.today().strftime("%Y%m%d")},
                         timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        closes[t] = pd.read_csv(io.StringIO(r.text), parse_dates=["Date"]).set_index("Date")["Close"]
    px = pd.DataFrame(closes)[tickers].sort_index()
    return normalize_bito_split(px), px, "stooq"


DIST_DROP = -0.08        # 하루 -8% 넘게 빠졌는데
DIST_MARKET = -0.03      # 다른 종목 중간값은 -3%보다 덜 빠졌고
DIST_RECENT = 15         # 최근 15거래일 안이며
DIST_SKIP = ("BITO",)    # (가상자산은 하루 급락이 흔해서 제외)
DIST_DROP_SEASONAL = -0.02  # 작년 이맘때(±20일) 1.5% 이상 분배한 종목이면 시장 대비 -2%만 넘게 빠져도 분배락으로 봄 (DBMF 12월 등)


def nasdaq_dividends(ticker):
    """Nasdaq 배당 공시 {ex-date: 금액}. 실패하면 빈 dict"""
    try:
        r = requests.get(f"https://api.nasdaq.com/api/quote/{ticker}/dividends",
                         params={"assetclass": "etf"}, timeout=15,
                         headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        rows = (((r.json() or {}).get("data") or {}).get("dividends") or {}).get("rows") or []
        out = {}
        for x in rows:
            try:
                d = pd.Timestamp(datetime.strptime(x["exOrEffDate"], "%m/%d/%Y"))
                out[d] = float(str(x["amount"]).replace("$", "").replace(",", ""))
            except Exception:
                continue
        return out
    except Exception:
        return {}


MONTHLY_MIN = 10         # 최근 13개월 중 10개월 이상 분배 → 매월 분배 종목으로 봄
DIV_CACHE = os.path.join("docs", "dividends_cache.json")
DIV_CACHE_HOURS = 6      # Massive 무료 플랜은 분당 5회라 6시간마다만 새로 받음
MASSIVE_COVERED = set()  # Massive에서 분배 정보를 받은 종목 (추정 규칙 생략)
DIV_STATUS = {"key": False, "ok": 0, "total": 0, "errors": {}, "fetched_at": None, "cached": False}


def massive_dividends(tickers):
    """Massive(구 Polygon) 분배금 공시 {종목: {ex-date: 금액}}. 환경변수 MASSIVE_API_KEY 필요.
    공시된(분배락 전) 분배금도 포함. 캐시 파일로 호출 횟수를 줄임. 실패 시 캐시 또는 빈 dict"""
    key = os.environ.get("MASSIVE_API_KEY", "").strip()
    DIV_STATUS.update(key=bool(key), total=len(tickers))
    cache = {}
    try:
        with open(DIV_CACHE, encoding="utf-8") as f:
            cache = json.load(f)
    except Exception:
        pass
    fresh = cache.get("fetched_at") and (
        datetime.now(timezone.utc) - datetime.fromisoformat(cache["fetched_at"])).total_seconds() < DIV_CACHE_HOURS * 3600
    data = cache.get("data", {})
    if key and not (fresh and all(t in data for t in tickers)):
        import time
        since = (date.today() - timedelta(days=400)).isoformat()
        ok = 0
        for k, t in enumerate(tickers):
            if k:
                time.sleep(13)                 # 분당 5회 제한
            rows = None
            for url, params in [
                ("https://api.massive.com/stocks/v1/dividends", {"ticker": t, "ex_dividend_date.gte": since, "limit": 100}),
                ("https://api.massive.com/v3/reference/dividends", {"ticker": t, "ex_dividend_date.gte": since, "limit": 100}),
            ]:
                try:
                    r = requests.get(url, params={**params, "apiKey": key}, timeout=20)
                    if r.status_code == 200:
                        rows = r.json().get("results") or []
                        break
                    print(f"Massive {t}: HTTP {r.status_code}")
                    DIV_STATUS["errors"][t] = f"HTTP {r.status_code}: {r.text[:120]}"
                    if r.status_code in (401, 403):
                        break
                except Exception as e:
                    print(f"Massive {t}: {e}")
                    DIV_STATUS["errors"][t] = str(e)[:120]
            if rows is None and DIV_STATUS["errors"].get(t, "").startswith(("HTTP 401", "HTTP 403")):
                print("Massive 키 오류 → 나머지 종목 건너뜀")
                break
            if rows is not None:
                DIV_STATUS.setdefault("rows", {})[t] = len(rows)
                data[t] = {x["ex_dividend_date"]: float(x.get("cash_amount", x.get("amount", 0)) or 0)
                           for x in rows if x.get("ex_dividend_date")}
                ok += 1
        if ok:
            cache = {"fetched_at": datetime.now(timezone.utc).isoformat(), "data": data}
            try:
                os.makedirs(os.path.dirname(DIV_CACHE), exist_ok=True)
                with open(DIV_CACHE, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False, indent=1, sort_keys=True)
            except Exception as e:
                print(f"배당 캐시 저장 실패: {e}")
        print(f"Massive 분배금: {ok}/{len(tickers)}종목 갱신")
        DIV_STATUS.update(ok=ok)
    elif key:
        DIV_STATUS.update(ok=sum(t in data for t in tickers), cached=True)
    DIV_STATUS["fetched_at"] = cache.get("fetched_at")
    try:
        os.makedirs("docs", exist_ok=True)
        with open(os.path.join("docs", "dividends_status.json"), "w", encoding="utf-8") as f:
            json.dump(DIV_STATUS, f, ensure_ascii=False, indent=1)
    except Exception:
        pass
    if not key:
        return {}
    return {t: {pd.Timestamp(d): v for d, v in data[t].items() if v > 0} for t in tickers if t in data}


def recorded_dividends(adj, raw, t):
    """제공처가 배당조정에 이미 반영한 분배 [(ex-date, 비율)]: 배당조정 비율(adj/raw)이 바뀐 날"""
    r = (adj[t] / raw[t].reindex(adj.index)).dropna()
    ch = r / r.shift(-1)                 # ex-date 전날 값 = 1 - 분배금/전일 종가
    ev = ch[(ch < 0.99999) & (ch > 0.5)]  # 1보다 큰 변화(분할 등)는 제외
    nxt = {d: r.index[r.index.get_loc(d) + 1] for d in ev.index}
    return [(nxt[d], 1 - v) for d, v in ev.items()]


def augment_dividends(adj, raw):
    """제공처가 아직 반영하지 않은 최근 분배금을 배당조정 종가에 반영.
    1) Massive 공시(전 종목, API 키 있을 때) + Nasdaq 공시(나스닥 상장 종목)
    2) 그래도 없으면 매월 분배 종목은 지난달 분배율로 추정.
    제공처가 나중에 반영하면 '마지막 반영일' 이후가 아니게 되어 이중 반영되지 않음."""
    adj = adj.copy()
    notes = []
    last_day = adj.index[-1]
    extra = massive_dividends(list(adj.columns))
    MASSIVE_COVERED.clear(); MASSIVE_COVERED.update(extra)
    for t in adj.columns:
        if raw[t].dropna().empty:
            continue
        rec = recorded_dividends(adj, raw, t)
        last_rec = rec[-1][0] if rec else pd.Timestamp("1900-01-01")
        rawt = raw[t].reindex(adj.index)
        added = []
        src = {**{d: (v, "Nasdaq 공시") for d, v in nasdaq_dividends(t).items()},
               **{d: (v, "Massive 공시") for d, v in extra.get(t, {}).items()}}
        for exd, (amt, how) in sorted(src.items()):
            if exd > last_day or exd < last_day - pd.Timedelta(days=60):
                continue
            if any(abs((exd - d).days) <= 7 for d, _ in rec) or any(abs((exd - d).days) <= 7 for d in added):
                continue                               # 출처마다 날짜가 하루이틀 다를 수 있어 같은 분배로 봄
            pos = adj.index.searchsorted(exd)          # 휴장일이면 다음 거래일
            if pos == 0 or pos >= len(adj.index):
                continue
            prev = rawt.iloc[pos - 1]
            if not (0 < amt < prev):
                continue
            adj.iloc[:pos, adj.columns.get_loc(t)] *= 1 - amt / prev
            added.append(adj.index[pos])
            notes.append(f"{t} {adj.index[pos]:%Y-%m-%d} 분배금 ${amt:.4f} 반영 ({how}, 제공처 미반영)")
        # 매월 분배 종목: 이번 달 분배가 아직 없고, 평소 분배일이 지났으면 지난달 비율로 추정
        recent = [(d, f) for d, f in rec if d > last_day - pd.DateOffset(months=13)]
        months = {d.to_period("M") for d, _ in recent}
        cur = last_day.to_period("M")
        if t not in extra and len(months) >= MONTHLY_MIN and cur not in months and not any(d.to_period("M") == cur for d in added):
            usual = int(pd.Series([d.day for d, _ in recent]).median())
            this_month = adj.index[adj.index.to_period("M") == cur]
            due = this_month[this_month.day >= usual]
            if len(due) >= 2:                          # 평소 분배일이 지나고 하루 이상 경과
                exd, frac = due[0], recent[-1][1]
                pos = adj.index.get_loc(exd)
                adj.iloc[:pos, adj.columns.get_loc(t)] *= 1 - frac
                notes.append(f"{t} {exd:%Y-%m-%d} 분배금 추정 반영 (지난달 분배율 {frac:.3%}, 제공처 미반영)")
    for n in notes:
        print("배당 보정:", n)
    return adj, notes


def fix_unrecorded_distributions(adj, raw):
    """분배락 당일 데이터 제공처가 배당조정을 아직 안 했으면(배당조정 종가 = 실제 종가로 급락) 보정.
    Nasdaq 공시에 분배금이 있으면 그 금액으로, 없으면 그날 하락을 0%로 보고 이전 가격을 조정.
    제공처가 나중에 조정을 반영하면 조건에 안 걸려 이중 보정되지 않음."""
    adj = adj.copy()
    notes = []
    a_ret, r_ret = adj.pct_change(), raw.reindex(adj.index).pct_change()
    others = [t for t in adj.columns if t not in DIST_SKIP]
    for d in adj.index[-DIST_RECENT:]:
        i = adj.index.get_loc(d)
        for t in others:
            rr, ar = r_ret.at[d, t], a_ret.at[d, t]
            if pd.isna(rr) or pd.isna(ar) or abs(ar - rr) > 0.002:
                continue
            rec = recorded_dividends(adj, raw, t)
            mkt = a_ret.loc[d, [x for x in others if x != t]].median()
            if pd.notna(mkt) and mkt < DIST_MARKET:
                continue                      # 시장 전체 급락이면 실제 하락으로 봄
            # 작년 같은 시기(±20일)에 1.5% 이상 큰 분배를 한 종목이고, 시장 대비 -2% 넘게 혼자 빠졌으면 분배락으로 봄
            seasonal = t not in MASSIVE_COVERED and any(345 <= (d - x).days <= 385 and f >= 0.015 for x, f in rec) \
                and not any(0 < (d - x).days <= 40 for x, _ in rec) \
                and rr - (mkt if pd.notna(mkt) else 0) < DIST_DROP_SEASONAL   # 올해 분배가 이미 반영됐으면 제외
            if rr > DIST_DROP and not seasonal:
                continue
            if any(0 < abs((d - x).days) <= 7 for x, _ in rec):
                continue                      # 근처에 이미 반영된 분배가 있으면 같은 분배로 봄
            ratio = (adj[t] / raw[t].reindex(adj.index)).iloc[:i].dropna()
            if ratio.empty or ratio.max() / ratio.min() - 1 < 0.001:
                continue                      # 분배금을 낸 적 없는 종목(GLD 등)이면 실제 하락
            prev = raw[t].reindex(adj.index).iloc[i - 1]
            div = nasdaq_dividends(t).get(pd.Timestamp(d.date()))
            if div and 0 < div < prev:
                factor, how = 1 - div / prev, f"분배금 ${div:.3f} (Nasdaq 공시)"
            else:
                factor, how = 1 + rr, f"분배금 미확인 → 당일 하락 {rr:.1%}를 0%로 간주"
                div = prev * -rr
            adj.loc[adj.index[:i], t] *= factor
            notes.append(f"{t} {d:%Y-%m-%d} 분배락 의심{' (작년 같은 시기 분배)' if seasonal else ''}: 데이터 제공처 미반영, {how}")
            print("보정:", notes[-1])
    return adj, notes


def load_fx(start):
    try:
        import yfinance as yf
        s = yf.download("KRW=X", start=start, progress=False)["Close"]
        return float(s.squeeze().dropna().iloc[-1])
    except Exception:
        return None


# ───────────── 전략 로직 ─────────────
def month_ends(px):
    return px.groupby(px.index.to_period("M")).tail(1)


def momentum(adj):
    """최신 종가 / 6개월 전 월말 - 1 (총수익률)"""
    m = month_ends(adj)
    return m.iloc[-1] / m.iloc[-1 - LOOKBACK] - 1


def select_top(score):
    s = score.dropna()
    return sorted(s.index, key=lambda t: (-s[t], UNIVERSE.index(t)))[:TOP_N]


def vol_window(today):
    today = pd.Timestamp(today)
    end_m = today.to_period("M")
    if today.day != today.days_in_month:
        end_m -= 1
    return (end_m - (VOL_MONTHS - 1)).start_time, end_m.end_time


def rp_weights(adj, top, today):
    vs, ve = vol_window(today)
    rets = adj[top].pct_change().dropna()
    rets = rets[(rets.index >= vs) & (rets.index <= ve)]
    vol = rets.std(ddof=1)
    w = pd.Series(erc_weights(rets.cov().values), index=top)
    return w, vol, (rets.index[0], rets.index[-1], len(rets))


def erc_weights(cov, iters=1000, tol=1e-12):
    """공분산 기반 동일위험기여(ERC) 해찾기: 각 종목의 w_i*(Σw)_i 가 같아지도록 (순환 좌표하강법)"""
    import math
    import numpy as np
    n = cov.shape[0]
    x = 1 / np.sqrt(np.diag(cov))
    x = x / x.sum()
    b = 1.0 / n
    for _ in range(iters):
        x_old = x.copy()
        for i in range(n):
            s = cov[i] @ x - cov[i, i] * x[i]
            x[i] = (-s + math.sqrt(s * s + 4 * cov[i, i] * b)) / (2 * cov[i, i])
        if np.max(np.abs(x - x_old)) < tol:
            break
    return x / x.sum()


def compute(adj, today=None):
    if today is None:
        today = datetime.now(timezone(timedelta(hours=8))).date()
    score = momentum(adj)
    top = select_top(score)
    aaa, vol, vwin = rp_weights(adj, top, today)
    dm = {}
    for t in top:
        k = t if score[t] >= 0 else CASH
        dm[k] = dm.get(k, 0) + 1 / TOP_N
    final = {}
    for t, w in aaa.items():
        final[t] = final.get(t, 0) + MIX["AAA"] * float(w)
    for t, w in dm.items():
        final[t] = final.get(t, 0) + MIX["DM"] * w
    btc_raw = final.get(BTC, 0.0)
    final = cap_btc(final)
    final = dict(sorted(final.items(), key=lambda kv: -kv[1]))
    return dict(score=score, top=top, aaa={t: float(aaa[t]) for t in top}, vol=vol,
                dm=dm, final=final, vwin=vwin, btc_raw=btc_raw)


def cap_btc(w):
    """BITO 비중이 BTC_CAP을 넘으면 초과분을 SGOV로"""
    if BTC_CAP is None or w.get(BTC, 0.0) <= BTC_CAP:
        return dict(w)
    w = dict(w)
    w[CASH] = w.get(CASH, 0.0) + w[BTC] - BTC_CAP
    w[BTC] = BTC_CAP
    return w


def monthly_signals(adj, n=12):
    """지난 n개월: 각 월말 종가로 계산 → 다음 달 보유"""
    out = []
    allme = list(month_ends(adj).index)
    me = [d for d in allme if d.to_period("M") < adj.index[-1].to_period("M")]
    for d in me[-n:]:
        sub = adj[adj.index <= d]
        if len(month_ends(sub)) < LOOKBACK + 1:
            continue
        r = compute(sub, today=d.to_period("M").end_time.normalize())
        d1 = allme[allme.index(d) + 1]
        ret = sum(w * (adj.at[d1, t] / adj.at[d, t] - 1) for t, w in r["final"].items())
        out.append({"hold": str(d.to_period("M") + 1), "final": r["final"], "top": r["top"],
                    "ret": float(ret), "partial": d1 == adj.index[-1] and d1.to_period("M") == adj.index[-1].to_period("M")
                    and d1 != (d1 + pd.offsets.BMonthEnd(0))})
    return out


def apply_band(cur, tgt, band=BAND):
    """cur(현재 보유비중)·tgt(산출비중) → (실행비중, 매매 생략 종목)"""
    new, skip = {}, []
    for t in set(cur) | set(tgt):
        c, g = cur.get(t, 0.0), tgt.get(t, 0.0)
        if t != CASH and c > 0 and g > 0 and abs(g - c) < band:
            new[t] = c
            if abs(g - c) > 1e-9:
                skip.append(t)
        else:
            new[t] = g
    new[CASH] = new.get(CASH, 0.0) + (1 - sum(new.values()))
    if new[CASH] < -1e-9:              # SGOV로 메울 수 없으면 산출비중대로
        return dict(tgt), []
    if BTC_CAP is not None and new.get(BTC, 0.0) > BTC_CAP:   # 밴드로 유지해도 상한은 넘지 않게
        new = cap_btc(new)
        if BTC in skip:
            skip.remove(BTC)
    new = {t: v for t, v in new.items() if v > 1e-6}
    return dict(sorted(new.items(), key=lambda kv: -kv[1])), skip


def drift(w, adj, d0, d1):
    v = {t: x * adj.at[d1, t] / adj.at[d0, t] for t, x in w.items()}
    tot = sum(v.values())
    return {t: x / tot for t, x in v.items()}


def band_path(adj, msig, res):
    """지난 n개월을 밴드 규칙대로 운용했다고 보고 월별 보유비중·수익률을 다시 계산 (msig 덮어씀).
    반환: 다음 리밸런싱 실행비중, 비교표"""
    if not msig:
        return dict(res["final"]), []
    allme = list(month_ends(adj).index)
    bym = {d.to_period("M"): d for d in allme}
    held, prev_d = None, None
    for m in msig:
        d = bym[pd.Period(m["hold"]) - 1]
        d1 = allme[allme.index(d) + 1]
        m["calc"] = m["final"]; m["calc_ret"] = m["ret"]
        if held is None:
            held, skip = dict(m["final"]), []
        else:
            held, skip = apply_band(drift(held, adj, prev_d, d), m["final"])
        m["final"], m["skip"] = held, skip
        m["ret"] = float(sum(w * (adj.at[d1, t] / adj.at[d, t] - 1) for t, w in held.items()))
        prev_d = d
    last = adj.index[-1]
    cur = drift(held, adj, prev_d, last) if last != prev_d else held
    exe, skip = apply_band(cur, res["final"])
    rows = []
    for t in sorted(set(cur) | set(res["final"]) | set(exe), key=lambda t: -exe.get(t, 0)):
        c, g, x = cur.get(t, 0.0), res["final"].get(t, 0.0), exe.get(t, 0.0)
        act = "유지(생략)" if t in skip else ("매도" if x < c - 1e-6 else ("매수" if x > c + 1e-6 else "유지"))
        rows.append({"t": t, "cur": c, "calc": g, "exec": x, "act": act})
    return exe, rows


def month_to_date(adj, msig):
    """이번 달 보유분(전월 말 신호)의 월초 이후 수익률"""
    if not msig:
        return None
    cur = msig[-1]
    if cur["hold"] != str(adj.index[-1].to_period("M")):
        return None
    d0 = month_ends(adj).index[-2]
    r = {t: float(adj[t].iloc[-1] / adj.at[d0, t] - 1) for t in cur["final"]}
    total = sum(w * r[t] for t, w in cur["final"].items())
    return {"hold": cur["hold"], "from": d0, "to": adj.index[-1], "w": cur["final"], "r": r, "total": total}


def track_stats(msig):
    """월별 수익률 요약 (진행 중인 달은 낙폭에만 포함)"""
    done = [m["ret"] for m in msig if not m["partial"]]
    if not done:
        return None
    eq, peak, dd, cur = 1.0, 1.0, 0.0, 0.0
    for m in msig:
        eq *= 1 + m["ret"]
        peak = max(peak, eq)
        cur = eq / peak - 1
        dd = min(dd, cur)
    cum = 1.0
    for x in done:
        cum *= 1 + x
    return {"n": len(done), "cum": cum - 1, "ann": cum ** (12 / len(done)) - 1,
            "best": max(done), "worst": min(done), "mdd": dd, "cur_dd": cur,
            "pos": sum(x >= 0 for x in done), "neg": sum(x < 0 for x in done)}


def write_xlsx(path, msig):
    """월별 수익률 엑셀 (누적·낙폭·요약은 수식)"""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter as L
    F = "Arial"
    wb = Workbook()
    ws = wb.active
    ws.title = "월별 수익률"
    ws["A1"] = "AAA + 듀얼모멘텀 50:50 · 월별 수익률"
    ws["A1"].font = Font(name=F, size=14, bold=True)
    ws["A2"] = "6개월 총수익률 Top5 · AAA(리스크패리티·ERC) 50% + 듀얼모멘텀(각 20%, 음수→SGOV) 50% · 배당 포함 · 파란색=입력값, 검은색=수식"
    ws["A2"].font = Font(name=F, size=9, color="6B7280")
    hd = ["보유월", "월 수익률", "상태", "누적 수익률", "고점 대비"] + UNIVERSE
    for j, h in enumerate(hd, 1):
        c = ws.cell(4, j, h)
        c.font = Font(name=F, size=10, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F2937")
        c.alignment = Alignment(horizontal="center")
    first = 5
    blue, base = Font(name=F, size=10, color="0000FF"), Font(name=F, size=10)
    yel = PatternFill("solid", fgColor="FEF3C7")
    for i, m in enumerate(msig):
        r = first + i
        ws.cell(r, 1, m["hold"]).font = base
        c = ws.cell(r, 2, round(m["ret"], 6)); c.font = blue; c.number_format = "0.00%"
        ws.cell(r, 3, "진행 중" if m["partial"] else "완료").font = base
        prev = f"D{r-1}" if i else "0"
        c = ws.cell(r, 4, f"=(1+{prev})*(1+B{r})-1"); c.font = base; c.number_format = "0.00%"
        c = ws.cell(r, 5, f"=(1+D{r})/MAX(1,1+MAX($D${first}:D{r}))-1"); c.font = base; c.number_format = "0.00%"
        for j, t in enumerate(UNIVERSE, 6):
            v = m["final"].get(t, 0)
            c = ws.cell(r, j, round(v, 4) if v else 0); c.font = blue; c.number_format = "0.0%;-0.0%;-"
        if m["partial"]:
            for j in range(1, len(hd) + 1):
                ws.cell(r, j).fill = yel
    last = first + len(msig) - 1
    s0 = last + 2
    rng_b, rng_c = f"B{first}:B{last}", f"C{first}:C{last}"
    items = [("완료 개월 수", f'=COUNTIF({rng_c},"완료")', "0"),
             ("누적 수익률 (완료)", f'=SUMPRODUCT((({rng_c})="완료")*LN(1+{rng_b}))', None),
             ("월평균 수익률", f'=AVERAGEIF({rng_c},"완료",{rng_b})', "0.00%"),
             ("플러스 개월", f'=COUNTIFS({rng_c},"완료",{rng_b},">=0")', "0"),
             ("마이너스 개월", f'=COUNTIFS({rng_c},"완료",{rng_b},"<0")', "0"),
             ("최고의 달", f'=_xlfn.MAXIFS({rng_b},{rng_c},"완료")', "0.00%"),
             ("최악의 달", f'=_xlfn.MINIFS({rng_b},{rng_c},"완료")', "0.00%"),
             ("최대 낙폭", f"=MIN(E{first}:E{last})", "0.00%"),
             ("현재 고점 대비", f"=E{last}", "0.00%")]
    ws.cell(s0, 1, "요약").font = Font(name=F, size=10, bold=True)
    for k, (a, f, nf) in enumerate(items, 1):
        ws.cell(s0 + k, 1, a).font = base
        c = ws.cell(s0 + k, 2, f); c.font = base
        if nf:
            c.number_format = nf
    # 누적은 로그합 → 지수 변환
    lr = s0 + 2
    ws.cell(lr, 2).value = f'=EXP(SUMPRODUCT((({rng_c})="완료")*LN(1+{rng_b})))-1'
    ws.cell(lr, 2).number_format = "0.00%"
    ws.cell(s0 + len(items) + 1, 1, "연환산 수익률").font = base
    c = ws.cell(s0 + len(items) + 1, 2, f"=(1+B{lr})^(12/B{s0+1})-1"); c.font = base; c.number_format = "0.00%"
    ws.column_dimensions["A"].width = 18
    for j in range(2, len(hd) + 1):
        ws.column_dimensions[L(j)].width = 10 if j <= 5 else 7
    ws.freeze_panes = "B5"
    wb.save(path)


def order_table(res, raw, capital, fx, holdings):
    last = raw.ffill().iloc[-1]
    rows = []
    tgt = res.get("exec", res["final"])
    for t, w in tgt.items():
        row = {"ticker": t, "final": w, "price": float(last[t])}
        if capital and fx:
            amt = capital * w / fx
            row["amount_usd"] = amt
            row["target_qty"] = math.floor(amt / last[t])
            if holdings:
                row["held"] = int(holdings.get(t, 0))
                row["trade"] = row["target_qty"] - row["held"]
        rows.append(row)
    if capital and fx and holdings:
        for t, q in holdings.items():
            if t not in tgt and int(q):
                rows.append({"ticker": t, "final": 0.0, "price": float(last.get(t, float("nan"))),
                             "target_qty": 0, "held": int(q), "trade": -int(q)})
    return rows


def update_history(path, asof, res):
    hist = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            hist = json.load(f)
    hist = [h for h in hist if h["date"] != asof]
    hist.append({"date": asof, "top": res["top"], "weights": {t: round(w, 4) for t, w in res["final"].items()}})
    hist = sorted(hist, key=lambda h: h["date"])[-60:]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=1)
    return hist


# ───────────── HTML ─────────────
def pct(v, d=1):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v*100:.{d}f}%"


def bars(weights, cls=""):
    e = html.escape
    return "".join(f"""<div class="wrow"><span class="tk">{e(t)}</span>
<div class="bar"><i class="{cls}" style="width:{w*100:.1f}%"></i></div><span class="num">{pct(w)}</span></div>"""
                   for t, w in weights.items())


def is_live(last_day):
    """마지막 가격이 '오늘' 미국 장중 가격인지 (뉴욕 시간 9:30~16:00, 평일)"""
    try:
        from zoneinfo import ZoneInfo
        ny = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        return False
    t = ny.hour * 60 + ny.minute
    return ny.weekday() < 5 and last_day.date() == ny.date() and 570 <= t < 960


def build_html(res, adj, rows, hist, msig, capital, fx, src, mtd=None, notes=None):
    e = html.escape
    asof = adj.index[-1].strftime("%Y-%m-%d")
    now_k = datetime.now(timezone(timedelta(hours=9)))
    kst = f"{now_k:%Y-%m-%d %H:%M} KST (베이징 {now_k - timedelta(hours=1):%H:%M})"
    live = is_live(adj.index[-1])
    ptxt = "장중가(약 15분 지연)" if live else "종가"

    smax = max(float(res["score"].abs().max()), 0.01)
    mom = ""
    for t in sorted(UNIVERSE, key=lambda t: -res["score"][t]):
        s = float(res["score"][t])
        sel = t in res["top"]
        tag = ("선정" if s >= 0 else f"선정→{CASH}") if sel else ""
        width = abs(s) / smax * 50
        side = f"left:50%;width:{width:.1f}%" if s >= 0 else f"left:{50-width:.1f}%;width:{width:.1f}%"
        mom += f"""<tr class="{'sel' if sel else ''}"><td class="tk">{e(t)}</td><td class="num">{s*100:+.2f}%</td>
<td class="mbar"><div><b style="{side}" class="{'neg' if s<0 else 'pos'}"></b><u></u></div></td><td class="tag">{tag}</td></tr>"""

    orders = ""
    if capital and fx:
        has_h = any("held" in r for r in rows)
        head = "<th>종목</th><th>비중</th><th>현재가($)</th><th>목표금액($)</th><th>목표수량</th>"
        if has_h:
            head += "<th>보유</th><th>매매</th>"
        body = ""
        for r in rows:
            body += (f"<tr><td class='tk'>{e(r['ticker'])}</td><td class='num'>{pct(r.get('final'))}</td>"
                     f"<td class='num'>{r['price']:,.2f}</td><td class='num'>{r.get('amount_usd',0):,.0f}</td>"
                     f"<td class='num'>{r.get('target_qty',0):,}</td>")
            if has_h:
                tr = r.get("trade", 0)
                c = "buy" if tr > 0 else ("sell" if tr < 0 else "")
                body += f"<td class='num'>{r.get('held',0):,}</td><td class='num {c}'>{tr:+,}</td>"
            body += "</tr>"
        orders = f"""<section><h2>매매 수량</h2><p class="muted">투자금 {capital:,.0f}원 · 환율 {fx:,.2f}원 · 소수점 이하 버림</p>
<div class="scroll"><table><tr>{head}</tr>{body}</table></div></section>"""

    divs = [n[1:] for n in (notes or []) if n[0] == "i"]
    note_div = (f"<div class='muted'>배당 보정 (데이터 제공처 반영 전까지): {e(' / '.join(divs))}</div>" if divs else "")
    st = DIV_STATUS
    if not st["key"]:
        src_txt = "분배금 공시: Massive 키 없음 (Nasdaq 공시·추정 사용)"
    elif st["ok"] == st["total"] and st["total"]:
        src_txt = f"분배금 공시: Massive {st['ok']}/{st['total']}종목 정상{' (캐시)' if st['cached'] else ''}"
    else:
        err = "; ".join(f"{k} {v}" for k, v in list(st["errors"].items())[:2])
        src_txt = f"분배금 공시: Massive {st['ok']}/{st['total']}종목만 수신 {err}"
    note_div += f"<div class='muted'>{e(src_txt)}</div>"
    cap_txt = f" · {BTC} 상한 {BTC_CAP*100:.0f}%" if BTC_CAP is not None else ""
    cap_note = ""
    if BTC_CAP is not None and res.get("btc_raw", 0) > BTC_CAP + 1e-9:
        cap_note = (f"<p class='muted'>{BTC} 산출 비중 {pct(res['btc_raw'])} → 상한 {BTC_CAP*100:.0f}% 적용, "
                    f"초과분 {pct(res['btc_raw'] - BTC_CAP)}는 {CASH}로</p>")
    band_html = ""
    if res.get("band_rows"):
        brs = "".join(f"<tr><td class='tk'>{e(r['t'])}</td><td class='num'>{pct(r['cur'])}</td><td class='num'>{pct(r['calc'])}</td>"
                      f"<td class='num'><b>{pct(r['exec'])}</b></td><td style='text-align:right' class='{'buy' if r['act']=='매수' else ('sell' if r['act']=='매도' else 'muted')}'>{r['act']}</td></tr>"
                      for r in res["band_rows"])
        band_html = (f"<details open><summary>현재 보유 → 산출 → 실행 비중</summary><table><tr><th>종목</th><th>현재 보유</th><th>산출</th><th>실행</th><th>매매</th></tr>{brs}</table>"
                     f"<p class='muted'>현재 보유 = 지난 12개월을 이 규칙대로 운용했다고 가정한 비중(가격 변동 반영). 계속 보유 종목은 산출 비중과 차이가 {BAND*100:.0f}%p 미만이면 매매를 생략하고, 그 차이는 {CASH}로 흡수합니다. 월별 수익률·엑셀도 밴드 적용 기준입니다.</p></details>")
    vw = res["vwin"]
    vtxt = f"{vw[0]:%Y-%m-%d} ~ {vw[1]:%Y-%m-%d}, {vw[2]}영업일"
    detail = "".join(f"<tr><td class='tk'>{e(t)}</td><td class='num'>{pct(float(res['vol'][t]),3)}</td>"
                     f"<td class='num'>{pct(res['aaa'][t])}</td></tr>" for t in res["top"])
    mtab = "".join(f"<tr><td style='white-space:nowrap'><b>{m['hold']}</b></td>"
                   f"<td class='num {'buy' if m['ret'] >= 0 else 'sell'}'>{m['ret']*100:+.2f}%{'*' if m['partial'] else ''}</td>"
                   "<td style='text-align:left;font-size:13px'>"
                   + " · ".join(f"{e(t)} {w*100:.1f}%" for t, w in m["final"].items()) + "</td></tr>"
                   for m in reversed(msig))
    st = track_stats(msig)
    msum = ""
    if st:
        kp = [("누적 (완료 " + str(st["n"]) + "개월)", st["cum"]), ("연환산", st["ann"]), ("최고의 달", st["best"]),
              ("최악의 달", st["worst"]), ("최대 낙폭", st["mdd"]), ("현재 고점 대비", st["cur_dd"])]
        msum = ("<div class='kpis'>" + "".join(
            f"<div class='kpi'><span>{a}</span><b class='{'buy' if v >= 0 else 'sell'}'>{v*100:+.2f}%</b></div>" for a, v in kp)
            + f"</div><p class='muted'>플러스 {st['pos']}개월 / 마이너스 {st['neg']}개월 · * 진행 중인 달 · "
            "<a href='monthly.xlsx' download>엑셀 다운로드</a></p>")
    used = [t for t in UNIVERSE if any(t in m["final"] for m in msig)]
    mat = ("<tr><th style='text-align:left'>보유월</th>" + "".join(f"<th>{e(t)}</th>" for t in used) + "</tr>"
           + "".join("<tr><td style='white-space:nowrap'><b>" + m["hold"][2:] + "</b></td>" + "".join(
               f"<td class='num'>{m['final'][t]*100:.0f}</td>" if t in m["final"] else "<td class='num muted'>·</td>"
               for t in used) + "</tr>" for m in reversed(msig))
           + "<tr><td><b>편입</b></td>" + "".join(
               f"<td class='num'><b>{sum(t in m['final'] for m in msig)}</b></td>" for t in used) + "</tr>")
    change = ""
    if len(hist) >= 2 and set(hist[-1]["top"]) != set(hist[-2]["top"]):
        a = sorted(set(hist[-1]["top"]) - set(hist[-2]["top"]))
        r_ = sorted(set(hist[-2]["top"]) - set(hist[-1]["top"]))
        change = f"<div class='alert'>직전 실행({hist[-2]['date']}) 대비 Top5 변경 — 편입: {', '.join(a) or '-'} / 편출: {', '.join(r_) or '-'}</div>"

    mtd_html = ""
    if mtd:
        rws = "".join(f"<tr><td class='tk'>{e(t)}</td><td class='num'>{pct(w)}</td>"
                      f"<td class='num {'buy' if mtd['r'][t] >= 0 else 'sell'}'>{mtd['r'][t]*100:+.2f}%</td>"
                      f"<td class='num'>{w*mtd['r'][t]*100:+.2f}%p</td></tr>" for t, w in mtd["w"].items())
        tc = "buy" if mtd["total"] >= 0 else "sell"
        mtd_html = (f"<section><h2>{mtd['hold']} 보유분 수익률 <span class='{tc}'>{mtd['total']*100:+.2f}%</span></h2>"
                    f"<p class='muted'>{mtd['from']:%Y-%m-%d} 종가 → {mtd['to']:%Y-%m-%d} {ptxt} · 배당 포함</p>"
                    f"<table><tr><th>종목</th><th>비중</th><th>수익률</th><th>기여도</th></tr>{rws}</table></section>")

    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>AAA+DM 리밸런싱 {asof}</title>
<style>
:root{{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mut:#6b7280;--line:#e5e7eb;--acc:#2563eb;--acc2:#0d9488;--pos:#16a34a;--neg:#dc2626}}
@media(prefers-color-scheme:dark){{:root{{--bg:#0f1115;--card:#181b22;--ink:#e6e8ec;--mut:#9aa1ad;--line:#2a2f3a;--acc:#60a5fa;--acc2:#2dd4bf;--pos:#4ade80;--neg:#f87171}}}}
*{{box-sizing:border-box}}body{{margin:0;font-family:-apple-system,"Apple SD Gothic Neo","Malgun Gothic",sans-serif;background:var(--bg);color:var(--ink)}}
main{{max-width:760px;margin:auto;padding:20px 16px 48px}}header h1{{font-size:20px;margin:0 0 4px}}.muted{{color:var(--mut);font-size:13px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-top:14px}}h2{{font-size:15px;margin:0 0 12px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}@media(max-width:560px){{.grid2{{grid-template-columns:1fr}}}}
.grid2 section{{margin-top:0}}.wrap{{margin-top:14px}}
.wrow{{display:flex;align-items:center;gap:10px;margin:8px 0}}.tk{{font-weight:600;min-width:48px}}
.bar{{flex:1;height:14px;background:var(--line);border-radius:7px;overflow:hidden}}.bar i{{display:block;height:100%;background:var(--acc)}}.bar i.t2{{background:var(--acc2)}}
.num{{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}}
table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:6px 4px;border-bottom:1px solid var(--line)}}th{{text-align:right;color:var(--mut);font-weight:500;font-size:12px}}th:first-child{{text-align:left}}
.mbar{{width:45%}}.mbar div{{position:relative;height:10px}}.mbar b{{position:absolute;top:0;height:10px;border-radius:2px}}.mbar u{{position:absolute;left:50%;top:-3px;height:16px;border-left:1px solid var(--mut)}}
b.pos{{background:var(--pos)}}b.neg{{background:var(--neg)}}tr.sel .tk{{color:var(--acc)}}
.tag{{font-size:12px;color:var(--mut);text-align:right;width:80px}}.buy{{color:var(--pos);font-weight:600}}.sell{{color:var(--neg);font-weight:600}}
.scroll{{overflow-x:auto}}.alert{{margin-top:14px;padding:10px 12px;border-radius:10px;background:#fef3c7;color:#92400e;font-size:14px}}
details summary{{cursor:pointer;font-size:14px;color:var(--mut)}}
.kpis{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:8px}}.kpi{{border:1px solid var(--line);border-radius:10px;padding:10px}}
.kpi span{{display:block;font-size:12px;color:var(--mut)}}.kpi b{{font-size:18px;font-variant-numeric:tabular-nums}}
table.mat td,table.mat th{{padding:5px 3px;font-size:13px}}a{{color:var(--acc)}}
</style></head><body><main>
<header><h1>AAA + 듀얼모멘텀 50:50 · 리밸런싱 신호</h1>
<div class="muted">가격 기준일 {asof} {ptxt} · 갱신 {kst} · 데이터 {e(src)} · 6개월 총수익률 · Top{TOP_N}</div></header>
{''.join(f'<div class="alert">⚠ {e(n[1:])}</div>' for n in (notes or []) if n[0] == '!')}{note_div}
{change}
{mtd_html}
<section><h2>다음 리밸런싱 예상 비중 <span class="muted">(±{BAND*100:.0f}%p 밴드 적용{cap_txt})</span></h2>{bars(res.get('exec', res['final']))}{cap_note}
{band_html}</section>
{orders}
<div class="grid2 wrap"><section><h2>AAA 50% (리스크패리티·ERC)</h2>{bars(res['aaa'])}</section>
<section><h2>듀얼모멘텀 50% (각 20%)</h2>{bars(res['dm'], 't2')}</section></div>
<section><h2>모멘텀 (6개월 총수익률)</h2><table>{mom}</table>
<p class="muted">상위 {TOP_N}개 선정. 듀얼모멘텀에서는 마이너스 종목의 20%를 {CASH}로 대체</p></section>
<section><h2>월별 수익률 · 매수 종목 (전월 말 기준)</h2>{msum}<div class="scroll"><table><tr><th style="text-align:left">보유월</th><th>수익률</th><th style="text-align:left">최종 비중</th></tr>{mtab}</table></div>
<p class="muted">예) 2026-10 = 9월 말 종가로 계산해 10월 한 달 보유</p></section>
<section><h2>종목별 비중 (%)</h2><div class="scroll"><table class="mat">{mat}</table></div>
<p class="muted">마지막 행은 지난 12개월 중 편입된 횟수</p></section>
<section><details><summary>AAA 리스크패리티(ERC, 공분산 해찾기) 상세 (기간 {vtxt})</summary>
<table><tr><th>종목</th><th>일변동성</th><th>AAA 비중</th></tr>{detail}</table></details></section>
<p class="muted">맨 위 비중은 가격 기준일 종가로 미리 계산한 값이며, 월말 종가로 확정됩니다. 투자 판단의 책임은 본인에게 있습니다.</p>
</main></body></html>"""


# ───────────── 실행 ─────────────
def load_config():
    path = os.path.join(HERE, "config.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["holdings"] = {k.upper(): v for k, v in (cfg.get("holdings") or {}).items()}
    return cfg


def main():
    ap = argparse.ArgumentParser(description="AAA + 듀얼모멘텀 50:50 자동 리밸런싱")
    ap.add_argument("--out", default=os.path.join(HERE, "report.html"))
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--public", action="store_true", help="투자금·보유수량 표시 안 함")
    a = ap.parse_args()

    cfg = load_config()
    capital = None if a.public else cfg.get("capital_krw")
    holdings = None if a.public else cfg.get("holdings")
    fx = cfg.get("fx_krw") or None

    start = date.today() - timedelta(days=640)
    print("가격 데이터 수집 중...")
    adj, raw, src = load_prices(UNIVERSE, start)
    adj = adj.ffill().dropna()
    adj, div_notes = augment_dividends(adj, raw)
    adj, dist_notes = fix_unrecorded_distributions(adj, raw)
    dist_notes = ["i" + n for n in div_notes] + ["!" + n for n in dist_notes]
    res = compute(adj)
    msig = monthly_signals(adj)
    res["exec"], res["band_rows"] = band_path(adj, msig, res)
    if capital and not fx:
        fx = load_fx(start)
    rows = order_table(res, raw, capital, fx, holdings)
    asof = adj.index[-1].strftime("%Y-%m-%d")
    hist = update_history(os.path.join(os.path.dirname(os.path.abspath(a.out)), "history.json"), asof, res)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(build_html(res, adj, rows, hist, msig, capital, fx, src, month_to_date(adj, msig), dist_notes))
    try:
        write_xlsx(os.path.join(os.path.dirname(os.path.abspath(a.out)), "monthly.xlsx"), msig)
    except Exception as ex:
        print(f"엑셀 생성 실패: {ex}")
    print(f"\n기준일 {asof}  Top5: {', '.join(res['top'])}")
    for t, w in res["exec"].items():
        print(f"  {t:5s} {w:7.2%}  (산출 {res['final'].get(t, 0):.2%})")
    print(f"\n결과 페이지: {a.out}")
    if not a.no_open:
        webbrowser.open("file://" + os.path.abspath(a.out))


if __name__ == "__main__":
    main()
