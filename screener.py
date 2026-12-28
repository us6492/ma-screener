"""
이평선판 종목 선별기 (국내 / 해외, 일봉)

조건 (가장 최근에 마감된 일봉 기준)
  1. SMA25 > 거가중100 > SMA200   (정배열)
  2. 오늘 거가중100 > 어제 거가중100
  * SMA200 기울기는 보지 않음

결과: site/kr/ (국내 이평선판), site/us/ (해외 이평선판)
"""

import html
import json
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import FinanceDataReader as fdr
import yfinance as yf

# ───────── 설정 (여기만 바꾸면 됨) ─────────
KR_MIN_MARCAP = 1_000_000_000_000   # 국내 시가총액 하한 (원). 0이면 제한 없음
US_MIN_MARCAP = 2_000_000_000       # 미국 시가총액 하한 (달러). 0이면 제한 없음
CHART_DAYS = 120                    # 카드 차트에 그릴 거래일 수
# ─────────────────────────────────────────

KST = ZoneInfo("Asia/Seoul")
NY = ZoneInfo("America/New_York")
SITE = Path("site")

KR_LIST = ("https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/"
           "master/data/listing/krx/{}.csv")
US_LIST = ("https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/"
           "main/{0}/{0}_full_tickers.json")


# ───────── 공통 ─────────
def number(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")


def drop_unfinished_bar(df, tz, close_hm):
    """장이 끝나기 전에 실행하면 오늘 봉은 미완성이므로 제외."""
    now = datetime.now(tz)
    if len(df) and df.index[-1].date() == now.date() and (now.hour, now.minute) < close_hm:
        return df.iloc[:-1]
    return df


def evaluate(df):
    df = df.dropna(subset=["Close", "Volume"])
    df = df[df["Close"] > 0].copy()
    df["SMA25"] = df["Close"].rolling(25).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()
    vol = df["Volume"].rolling(100).sum()
    df["VWMA100"] = (df["Close"] * df["Volume"]).rolling(100).sum() / vol.where(vol > 0)
    df["OK"] = ((df["SMA25"] > df["VWMA100"])
                & (df["VWMA100"] > df["SMA200"])
                & (df["VWMA100"] > df["VWMA100"].shift(1)))
    return df


def streak(flags):
    count = 0
    for v in reversed(flags.tolist()):
        if not v:
            break
        count += 1
    return count


def screen(universe, prices):
    """universe: Code, Name, Market, Marcap"""
    if not prices:
        raise SystemExit("일봉 데이터를 받지 못했습니다.")
    base = pd.Series([d.index[-1] for d in prices.values()]).mode().max()
    rows, short, halted = [], 0, 0
    for u in universe.itertuples():
        raw = prices.get(u.Code)
        if raw is None:
            continue
        if raw.index[-1] < base or raw["Volume"].iloc[-1] == 0:
            halted += 1
            continue
        df = evaluate(raw)
        if len(df) < 201:            # 200일선을 판정할 수 없음
            short += 1
            continue
        if not df["OK"].iloc[-1]:
            continue
        last, prev = df.iloc[-1], df.iloc[-2]
        rows.append({
            "code": u.Code, "name": str(u.Name), "market": u.Market,
            "marcap": float(u.Marcap), "close": float(last["Close"]),
            "change": float((last["Close"] / prev["Close"] - 1) * 100),
            "gap": float((last["Close"] / last["SMA25"] - 1) * 100),
            "days": streak(df["OK"]),
            "chart": sparkline(df),
        })
    rows.sort(key=lambda r: (r["days"], -r["marcap"]))
    stats = {"date": base.strftime("%Y-%m-%d"), "universe": len(universe),
             "failed": len(universe) - len(prices), "halted": halted, "short": short}
    return rows, stats


# ───────── 국내 ─────────
def kr_universe():
    for back in range(30):
        day = (datetime.now(KST) - timedelta(days=back)).strftime("%Y-%m-%d")
        try:
            df = pd.read_csv(KR_LIST.format(day), dtype={"Code": str})
        except Exception:
            continue
        if "Marcap" in df and number(df["Marcap"]).notna().mean() > 0.5:
            break
    else:
        raise SystemExit("국내 종목 목록을 받지 못했습니다.")
    df["Code"] = df["Code"].astype(str).str.zfill(6)
    df["Marcap"] = number(df["Marcap"])
    df = df[~df["Market"].astype(str).str.upper().str.contains("KONEX")]
    df = df[df["Code"].str.endswith("0")]          # 우선주 제외
    df = df[df["Marcap"] >= KR_MIN_MARCAP]
    return df[["Code", "Name", "Market", "Marcap"]].reset_index(drop=True), day


def kr_price(code):
    start = (datetime.now(KST) - timedelta(days=730)).strftime("%Y-%m-%d")
    for attempt in range(3):
        try:
            df = fdr.DataReader(f"NAVER:{code}", start)
            if df is not None and len(df):
                df = drop_unfinished_bar(df, KST, (15, 40))
                return code, (df if len(df) else None)
        except Exception as e:
            print(code, repr(e)[:200])
        time.sleep(1 + attempt)
    return code, None


def kr_prices(codes):
    with ThreadPoolExecutor(max_workers=6) as pool:
        return {c: d for c, d in pool.map(kr_price, codes) if d is not None}


# ───────── 미국 ─────────
def us_universe():
    frames = []
    for ex in ("nasdaq", "nyse", "amex"):
        d = pd.read_json(US_LIST.format(ex), dtype=False)
        d["Market"] = ex.upper()
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["Marcap"] = number(df["marketCap"]).fillna(0)
    bad_name = r"Warrant|\bUnits?\b|\bRights?\b|Preferred|Notes due|Debenture"
    df = df[~df["symbol"].str.contains(r"\^")
            & ~df["name"].str.contains(bad_name, case=False, regex=True)
            & (df["Marcap"] >= US_MIN_MARCAP)]
    df = df.assign(Code=df["symbol"].str.strip().str.replace("/", "-", regex=False),
                   Name=df["name"].str.replace(
                       r" (Class [A-C] )?(Common Stock|Common Shares|Ordinary Shares?|American Depositary).*$", "", regex=True))
    df = df.drop_duplicates("Code")
    return df[["Code", "Name", "Market", "Marcap"]].reset_index(drop=True)


def us_prices(codes):
    codes = list(codes)
    prices = {}
    for round_no in range(3):                       # 실패분은 두 번 더 시도
        todo = [c for c in codes if c not in prices]
        if not todo:
            break
        if round_no:
            time.sleep(60)
        for i in range(0, len(todo), 100):
            chunk = todo[i:i + 100]
            try:
                data = yf.download(chunk, period="2y", interval="1d", group_by="ticker",
                                   auto_adjust=False, progress=False, threads=True)
            except Exception as e:
                print("미국 시세 오류", repr(e)[:200])
                continue
            for c in chunk:
                try:
                    df = data[c].dropna(subset=["Close", "Volume"])
                except KeyError:
                    continue
                df = drop_unfinished_bar(df, NY, (16, 15))
                if len(df):
                    prices[c] = df
            print(f"  미국 {len(prices)}/{len(codes)}", flush=True)
            time.sleep(2)
    if len(prices) < len(codes) * 0.7:
        raise SystemExit(f"미국 시세 수신 부족: {len(prices)}/{len(codes)}")
    return prices


# ───────── 화면 ─────────
def sparkline(df, w=320, h=110):
    d = df.tail(CHART_DAYS)
    cols = ["Close", "SMA25", "VWMA100", "SMA200"]
    lo, hi = d[cols].min().min(), d[cols].max().max()
    span = (hi - lo) or 1
    step = w / max(len(d) - 1, 1)
    lines = []
    for col, cls in zip(cols, ["c", "a", "b", "d"]):
        pts = " ".join(f"{i * step:.1f},{h - 4 - (v - lo) / span * (h - 8):.1f}"
                       for i, v in enumerate(d[col]) if pd.notna(v))
        lines.append(f'<polyline class="{cls}" points="{pts}"/>')
    return f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">{"".join(lines)}</svg>'


PAGE = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<meta name="theme-color" content="#0f1115">
<link rel="manifest" href="manifest.webmanifest">
<link rel="icon" href="icon-192.png">
<style>
:root{--bg:#0f1115;--card:#181b21;--fg:#e8eaed;--sub:#9aa0aa;--line:#2a2e37}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif}
h1{font-size:20px;margin:0 0 4px}.sub{color:var(--sub);font-size:13px;margin:3px 0}
.bar{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}
input,select{padding:8px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);font-size:14px}
#grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(280px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;text-decoration:none;color:inherit;min-width:0}
.row{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.name{font-weight:700;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}.row span:last-child{white-space:nowrap}
.up{color:#e5383b}.down{color:#4c8dff}
.new{background:#e5383b;color:#fff;border-radius:4px;font-size:11px;padding:1px 5px;margin-right:4px}
svg{width:100%;height:110px;margin-top:8px}
polyline{fill:none;stroke-width:1.4;vector-effect:non-scaling-stroke}
.c{stroke:var(--fg);stroke-width:1}.a{stroke:#f59e0b}.b{stroke:#10b981}.d{stroke:#e5383b}
b{margin-right:10px;font-weight:600}
</style></head><body>
<h1>__TITLE__ · __COUNT__개</h1>
<p class="sub">기준일 __DATE__ · 대상 __UNIVERSE__종목 · 신규 __NEW__개</p>
<p class="sub">__NOTE__</p>
<p class="sub">제외: 수신 실패 __FAILED__ · 거래정지 __HALTED__ · 상장기간 부족 __SHORT__</p>
<p class="sub"><b>━ 종가</b><b style="color:#f59e0b">━ SMA25</b><b style="color:#10b981">━ 거가중100</b><b style="color:#e5383b">━ SMA200</b></p>
<div class="bar">
<input id="q" placeholder="종목명·코드 검색">
<select id="sort">
<option value="days">최근 진입순</option>
<option value="marcap">시가총액순</option>
<option value="gap">25일선 이격 낮은순</option>
<option value="change">등락률순</option>
</select>
<label class="sub"><input type="checkbox" id="only"> 신규만</label>
</div>
<div id="grid">__CARDS__</div>
<script>
const grid=document.getElementById('grid'),q=document.getElementById('q'),
sort=document.getElementById('sort'),only=document.getElementById('only');
function render(){
  const k=sort.value,desc=(k==='marcap'||k==='change'),cards=[...grid.children];
  cards.sort((a,b)=>desc?b.dataset[k]-a.dataset[k]:a.dataset[k]-b.dataset[k]);
  cards.forEach(c=>{
    const hit=c.dataset.key.includes(q.value.toLowerCase());
    c.style.display=hit&&(!only.checked||c.dataset.days==='1')?'':'none';
    grid.appendChild(c);
  });
}
[q,sort,only].forEach(e=>e.addEventListener('input',render));
const loaded=Date.now();
document.addEventListener('visibilitychange',()=>{
  if(!document.hidden&&Date.now()-loaded>600000) location.reload();
});
</script></body></html>"""


def card(r, market):
    cls = "up" if r["change"] > 0 else "down" if r["change"] < 0 else ""
    badge = '<span class="new">신규</span>' if r["days"] == 1 else ""
    name, code = html.escape(r["name"]), html.escape(r["code"])
    if market == "kr":
        url = f"https://finance.naver.com/item/main.naver?code={code}"
        price, cap = f'{r["close"]:,.0f}원', f'{r["marcap"] / 1e12:,.1f}조'
    else:
        url = f"https://www.tradingview.com/chart/?symbol={code.replace('-', '.')}"
        price, cap = f'${r["close"]:,.2f}', f'${r["marcap"] / 1e9:,.1f}B'
    return (
        f'<a class="card" href="{url}" target="_blank" data-key="{name.lower()} {code.lower()}" '
        f'data-days="{r["days"]}" data-marcap="{r["marcap"]}" data-gap="{r["gap"]}" '
        f'data-change="{r["change"]}">'
        f'<div class="row"><span class="name">{badge}{name}</span>'
        f'<span class="{cls}">{price} {r["change"]:+.2f}%</span></div>'
        f'<div class="row sub"><span>{code} · {r["market"]} · {cap}</span>'
        f'<span>25선 {r["gap"]:+.1f}% · {r["days"]}일째</span></div>'
        f'{r["chart"]}</a>'
    )


def make_icon(size, market):
    """앱 아이콘: 선 세 개. 국내는 어두운 빨강, 해외는 남색 바탕."""
    bg = (60, 16, 20) if market == "kr" else (14, 28, 64)
    lines = [(.56, (245, 158, 11)), (.70, (16, 185, 129)), (.84, (240, 240, 240))]
    raw = bytearray()
    for j in range(size):
        raw.append(0)
        for i in range(size):
            x, y, color = i / size, j / size, bg
            for start, rgb in lines:
                if .18 <= x <= .82 and abs(y - (start - (x - .18) * .62)) < .032:
                    color = rgb
            raw.extend(color)

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + chunk(b"IEND", b""))


def save(market, title, note, rows, stats):
    folder = SITE / market
    folder.mkdir(parents=True, exist_ok=True)
    page = PAGE
    for k, v in {"TITLE": title, "COUNT": len(rows), "DATE": stats["date"],
                 "UNIVERSE": stats["universe"], "NEW": sum(r["days"] == 1 for r in rows),
                 "NOTE": note, "FAILED": stats["failed"], "HALTED": stats["halted"],
                 "SHORT": stats["short"]}.items():
        page = page.replace(f"__{k}__", str(v))
    page = page.replace("__CARDS__", "".join(card(r, market) for r in rows))
    (folder / "index.html").write_text(page, encoding="utf-8")
    icons = []
    for size in (192, 512):
        (folder / f"icon-{size}.png").write_bytes(make_icon(size, market))
        icons.append({"src": f"icon-{size}.png", "sizes": f"{size}x{size}",
                      "type": "image/png", "purpose": "any"})
    # id 를 넣지 않아야 두 앱이 서로 다른 앱으로 설치됨
    manifest = {"name": title, "short_name": title, "start_url": "./", "scope": "./",
                "display": "standalone", "background_color": "#0f1115",
                "theme_color": "#0f1115", "icons": icons}
    (folder / "manifest.webmanifest").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    print(f"{title}: 기준일 {stats['date']}, {len(rows)}종목")


def main():
    universe, day = kr_universe()
    print(f"국내 대상 {len(universe)}종목")
    rows, stats = screen(universe, kr_prices(universe["Code"]))
    cap = f"시총 {KR_MIN_MARCAP / 1e12:g}조원 이상" if KR_MIN_MARCAP else "시총 제한 없음"
    save("kr", "국내 이평선판", f"{cap} · 우선주 제외 · 목록 {day}", rows, stats)

    universe = us_universe()
    print(f"미국 대상 {len(universe)}종목")
    rows, stats = screen(universe, us_prices(universe["Code"]))
    cap = f"시총 {US_MIN_MARCAP / 1e8:,.0f}억달러 이상" if US_MIN_MARCAP else "시총 제한 없음"
    save("us", "해외 이평선판", f"{cap} · 나스닥·NYSE·AMEX", rows, stats)

    (SITE / "index.html").write_text(
        '<!DOCTYPE html><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<p style="font-size:20px"><a href="kr/">국내 이평선판</a></p>'
        '<p style="font-size:20px"><a href="us/">해외 이평선판</a></p>', encoding="utf-8")


if __name__ == "__main__":
    main()
