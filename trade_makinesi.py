"""
TRADE MAKİNESİ
Piyasa seç -> 30-40 enstrüman tara -> haber/bilanço (±48 saat) -> 10.000 Monte Carlo
-> AL / SAT / BEKLE sinyali -> stop (en fazla %5) + kâr al (%10-15) + risk ve pozisyon boyu

Çalıştırma:
    pip install -r requirements.txt
    streamlit run trade_makinesi.py

İsteğe bağlı: ANTHROPIC_API_KEY ortam değişkeni tanımlıysa haber başlıkları Claude ile yorumlanır,
yoksa basit bir anahtar kelime puanlaması kullanılır.

UYARI: Bu bir analiz aracıdır, yatırım tavsiyesi değildir. Emir göndermez.
"""
import os
import math
import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

try:
    import yfinance as yf
except ImportError:  # demo modunda yfinance olmadan da açılır
    yf = None

DEMO = os.environ.get("TRADE_DEMO") == "1"

st.set_page_config(page_title="Trade Makinesi", page_icon="📈", layout="wide")

# ----------------------------------------------------------------------------
# 1) PİYASALAR VE TARANACAK ENSTRÜMANLAR
# ----------------------------------------------------------------------------
MARKETS = {
    "Nasdaq / ABD hisse": [
        "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "COST", "NFLX",
        "AMD", "ADBE", "PEP", "CSCO", "TMUS", "INTC", "QCOM", "TXN", "AMGN", "INTU",
        "AMAT", "ISRG", "BKNG", "HON", "MU", "LRCX", "ADI", "PANW", "KLAC", "SBUX",
        "MDLZ", "GILD", "REGN", "VRTX", "ADP", "MRVL", "CRWD", "ABNB", "PYPL", "ASML",
    ],
    "BIST": [s + ".IS" for s in [
        "THYAO", "GARAN", "AKBNK", "ISCTR", "YKBNK", "KCHOL", "SAHOL", "ASELS", "TUPRS", "BIMAS",
        "EREGL", "FROTO", "TOASO", "SISE", "PETKM", "PGSUS", "TCELL", "TTKOM", "ARCLK", "KRDMD",
        "HEKTS", "SASA", "EKGYO", "ENKAI", "MGROS", "ULKER", "VESTL", "TAVHL", "DOAS", "ALARK",
        "OYAKC", "GUBRF", "SOKM", "AEFES", "TRALT", "KOZAA", "ASTOR", "CCOLA", "MAVI", "TKFEN",
    ]],
    "Kripto": [s + "-USD" for s in [
        "BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "AVAX", "DOT", "LINK",
        "TRX", "LTC", "BCH", "ATOM", "NEAR", "XLM", "ETC", "FIL", "HBAR", "ICP",
        "AAVE", "ALGO", "XMR", "VET", "INJ", "RNDR", "SHIB", "MKR", "SAND", "MANA",
    ]],
    "Altın / Emtia": [
        "GC=F", "SI=F", "PL=F", "PA=F", "HG=F", "CL=F", "BZ=F", "NG=F", "RB=F", "HO=F",
        "ZW=F", "ZC=F", "ZS=F", "KC=F", "SB=F", "CC=F", "CT=F", "LE=F", "GLD", "SLV",
    ],
    "Döviz / DXY": [
        "DX-Y.NYB", "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X", "USDCAD=X",
        "NZDUSD=X", "EURGBP=X", "EURJPY=X", "GBPJPY=X", "USDTRY=X", "EURTRY=X", "GBPTRY=X",
        "USDCNH=X", "USDMXN=X", "USDZAR=X", "XAUUSD=X",
    ],
    "Endeksler": [
        "^GSPC", "^NDX", "^IXIC", "^DJI", "^RUT", "XU100.IS", "XU030.IS", "^GDAXI", "^FTSE",
        "^FCHI", "^STOXX50E", "^N225", "^HSI", "^KS11", "^BSESN", "^VIX",
    ],
}

NAMES = {
    "GC=F": "Altın (ons)", "SI=F": "Gümüş", "PL=F": "Platin", "PA=F": "Paladyum", "HG=F": "Bakır",
    "CL=F": "Petrol WTI", "BZ=F": "Petrol Brent", "NG=F": "Doğalgaz", "RB=F": "Benzin", "HO=F": "Isıtma yağı",
    "ZW=F": "Buğday", "ZC=F": "Mısır", "ZS=F": "Soya", "KC=F": "Kahve", "SB=F": "Şeker", "CC=F": "Kakao",
    "CT=F": "Pamuk", "LE=F": "Canlı sığır", "DX-Y.NYB": "DXY (Dolar endeksi)", "XAUUSD=X": "XAU/USD spot",
    "^GSPC": "S&P 500", "^NDX": "Nasdaq 100", "^IXIC": "Nasdaq Bileşik", "^DJI": "Dow Jones",
    "^RUT": "Russell 2000", "XU100.IS": "BIST 100", "XU030.IS": "BIST 30", "^GDAXI": "DAX",
    "^FTSE": "FTSE 100", "^FCHI": "CAC 40", "^STOXX50E": "Euro Stoxx 50", "^N225": "Nikkei 225",
    "^HSI": "Hang Seng", "^KS11": "KOSPI", "^BSESN": "Sensex", "^VIX": "VIX (korku endeksi)",
}


def nice(t):
    return NAMES.get(t, t.replace(".IS", "").replace("-USD", "").replace("=X", ""))


# ----------------------------------------------------------------------------
# VERİ
# ----------------------------------------------------------------------------
def demo_history(tickers):
    """Sadece test için: sentetik fiyat serileri."""
    out = {}
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=520)
    for i, t in enumerate(tickers):
        rng = np.random.default_rng(i)
        drift = rng.normal(0, 0.0008)
        vol = rng.uniform(0.008, 0.035)
        c = 100 * np.exp(np.cumsum(rng.normal(drift, vol, len(idx))))
        o = c * (1 + rng.normal(0, vol / 3, len(idx)))
        h = np.maximum(o, c) * (1 + abs(rng.normal(0, vol / 2, len(idx))))
        l = np.minimum(o, c) * (1 - abs(rng.normal(0, vol / 2, len(idx))))
        out[t] = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c}, index=idx)
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fetch_history(tickers: tuple):
    if DEMO or yf is None:
        return demo_history(tickers)
    raw = yf.download(list(tickers), period="2y", interval="1d", group_by="ticker",
                      auto_adjust=True, progress=False, threads=True)
    out = {}
    for t in tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if t not in raw.columns.get_level_values(0):
                    continue
                df = raw[t]
            else:
                df = raw
            df = df[["Open", "High", "Low", "Close"]].dropna()
            if len(df) >= 120:
                out[t] = df
        except Exception:
            continue
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fetch_news(ticker: str):
    """Yahoo Finance haber başlıkları + yaklaşan bilanço tarihi."""
    items, events = [], []
    if DEMO or yf is None:
        return items, events
    try:
        tk = yf.Ticker(ticker)
    except Exception:
        return items, events
    try:
        for n in (tk.news or [])[:25]:
            c = n.get("content", n) if isinstance(n, dict) else {}
            title = c.get("title") or n.get("title") or ""
            ts = None
            if n.get("providerPublishTime"):
                ts = dt.datetime.fromtimestamp(n["providerPublishTime"], tz=dt.timezone.utc)
            elif c.get("pubDate"):
                ts = pd.to_datetime(c["pubDate"], utc=True).to_pydatetime()
            link = None
            if isinstance(c.get("canonicalUrl"), dict):
                link = c["canonicalUrl"].get("url")
            link = link or n.get("link")
            src = c["provider"].get("displayName") if isinstance(c.get("provider"), dict) else n.get("publisher")
            if title:
                items.append({"title": title, "time": ts, "link": link, "src": src or ""})
    except Exception:
        pass
    try:
        cal = tk.calendar
        dates = []
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            dates = ed if isinstance(ed, (list, tuple)) else ([ed] if ed is not None else [])
        elif isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            dates = list(cal.loc["Earnings Date"].values)
        for d in dates:
            events.append(("Bilanço açıklaması", pd.Timestamp(d).date()))
    except Exception:
        pass
    return items, events


# ----------------------------------------------------------------------------
# 2) TEKNİK TARAMA
# ----------------------------------------------------------------------------
def indicators(df):
    c, h, l = df["Close"], df["High"], df["Low"]
    sma20, sma50, sma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    ret = np.log(c).diff().dropna()

    last = float(c.iloc[-1])
    vol_d = float(ret.iloc[-252:].std())
    m1 = last / float(c.iloc[-22]) - 1
    m3 = last / float(c.iloc[-64]) - 1
    s20, s50 = float(sma20.iloc[-1]), float(sma50.iloc[-1])
    s200 = float(sma200.iloc[-1]) if not math.isnan(sma200.iloc[-1]) else float("nan")
    slope50 = float(sma50.iloc[-1] / sma50.iloc[-11] - 1)
    r = float(rsi.iloc[-1]) if not math.isnan(rsi.iloc[-1]) else 50.0

    score = 0.0
    score += 15 if last > s20 else -15
    score += 20 if last > s50 else -20
    if not math.isnan(s200):
        score += 20 if s50 > s200 else -20
    score += 15 * np.sign(slope50)
    score += 15 * np.tanh(m1 / (vol_d * math.sqrt(21) + 1e-9))
    score += 15 * np.tanh(m3 / (vol_d * math.sqrt(63) + 1e-9))
    if r > 75:
        score -= 8   # aşırı alım: yükselişte geri çekilme riski
    elif r < 25:
        score += 8   # aşırı satım: düşüşte tepki riski
    score = float(np.clip(score, -100, 100))

    label = "Yükseliş" if score >= 35 else ("Düşüş" if score <= -35 else "Yatay / kararsız")
    return {
        "last": last, "sma20": s20, "sma50": s50, "sma200": s200, "rsi": r,
        "atr_pct": float(atr.iloc[-1] / last), "vol_d": vol_d, "vol_ann": vol_d * math.sqrt(252),
        "m1": m1, "m3": m3, "score": score, "label": label,
        "hi52": float(c.iloc[-252:].max()), "lo52": float(c.iloc[-252:].min()),
    }


# ----------------------------------------------------------------------------
# 3) HABER / VERİ / BİLANÇO (±48 saat)
# ----------------------------------------------------------------------------
POS = ["beat", "beats", "surge", "soar", "jump", "rally", "upgrade", "record", "raise", "raises",
       "growth", "strong", "bullish", "buyback", "approval", "outperform", "gain", "rise", "rises",
       "rekor", "yükseliş", "artış", "kâr", "kar açıkladı", "temettü", "onay", "yükseldi", "sözleşme"]
NEG = ["miss", "misses", "plunge", "fall", "falls", "drop", "slump", "downgrade", "cut", "lawsuit",
       "probe", "weak", "bearish", "loss", "recall", "fraud", "warning", "sell-off", "tumble", "sink",
       "düşüş", "zarar", "ceza", "soruşturma", "geriledi", "düştü", "iflas", "dava"]


def keyword_score(titles):
    s = 0
    for t in titles:
        t = t.lower()
        s += sum(w in t for w in POS) - sum(w in t for w in NEG)
    return float(np.tanh(s / 3)) if titles else 0.0


@st.cache_data(ttl=900, show_spinner=False)
def claude_score(ticker, titles: tuple):
    """ANTHROPIC_API_KEY varsa başlıkları Claude yorumlar. Yoksa None döner."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key or not titles:
        return None
    try:
        import anthropic, json
        client = anthropic.Anthropic(api_key=key)
        prompt = (
            f"{ticker} için son 48 saatin haber başlıkları:\n- " + "\n- ".join(titles) +
            "\n\nFiyat üzerindeki kısa vadeli etkiyi değerlendir. SADECE şu JSON'u döndür: "
            '{"skor": -1 ile 1 arası sayı, "ozet": "Türkçe tek cümle"}'
        )
        msg = client.messages.create(model="claude-haiku-5-5", max_tokens=200,
                                     messages=[{"role": "user", "content": prompt}])
        txt = msg.content[0].text
        data = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
        return float(np.clip(data["skor"], -1, 1)), str(data.get("ozet", ""))
    except Exception:
        return None


def analyze_news(ticker):
    items, events = fetch_news(ticker)
    now = dt.datetime.now(dt.timezone.utc)
    recent = [i for i in items if i["time"] and i["time"] >= now - dt.timedelta(hours=48)]
    today = dt.date.today()
    upcoming = [e for e in events if today <= e[1] <= today + dt.timedelta(days=2)]
    titles = tuple(i["title"] for i in recent)
    cl = claude_score(ticker, titles)
    if cl:
        score, summary, method = cl[0], cl[1], "Claude"
    else:
        score, summary, method = keyword_score(titles), "", "anahtar kelime"
    return {"score": score, "recent": recent, "upcoming": upcoming, "summary": summary, "method": method}


# ----------------------------------------------------------------------------
# 4) 10.000 MONTE CARLO
# ----------------------------------------------------------------------------
def levels(ind, sl_max, tp_min, tp_max):
    sl = float(np.clip(2 * ind["atr_pct"], 0.01, sl_max))
    w = float(np.clip((ind["vol_ann"] - 0.10) / (0.60 - 0.10), 0, 1))  # oynak ürün -> üst sınır
    tp = tp_min + w * (tp_max - tp_min)
    return sl, tp


def monte_carlo(close, side, sl, tp, horizon, n=10_000, neutral=False, block=5, seed=7):
    """Geçmiş günlük getirilerden blok bootstrap ile n fiyat yolu üretir.
    neutral=True: tarihsel trend çıkarılır (saf oynaklık / şans testi)."""
    r = np.log(close).diff().dropna().values[-252:]
    if neutral:
        r = r - r.mean()
    rng = np.random.default_rng(seed)
    nb = math.ceil(horizon / block)
    starts = rng.integers(0, len(r) - block, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :horizon]
    paths = np.exp(np.cumsum(r[idx], axis=1))  # giriş = 1

    if side == "long":
        hit_tp, hit_sl = paths >= 1 + tp, paths <= 1 - sl
    else:
        hit_tp, hit_sl = paths <= 1 - tp, paths >= 1 + sl
    never = horizon + 1
    f_tp = np.where(hit_tp.any(1), hit_tp.argmax(1), never)
    f_sl = np.where(hit_sl.any(1), hit_sl.argmax(1), never)
    loss = (f_sl <= f_tp) & (f_sl < never)          # aynı gün: temkinli -> stop sayılır
    win = (f_tp < f_sl)
    final = paths[:, -1]
    open_pnl = (final - 1) if side == "long" else (1 - final)
    pnl = np.where(win, tp, np.where(loss, -sl, open_pnl))
    d_tp = f_tp[win] + 1      # hedefe ulaşılan gün (1 = ilk işlem günü)
    d_sl = f_sl[loss] + 1
    return {
        "d_tp_avg": float(d_tp.mean()) if d_tp.size else float("nan"),
        "d_tp_med": float(np.median(d_tp)) if d_tp.size else float("nan"),
        "d_tp_fast": float(np.percentile(d_tp, 25)) if d_tp.size else float("nan"),
        "d_sl_avg": float(d_sl.mean()) if d_sl.size else float("nan"),
        "p_tp": float(win.mean()), "p_sl": float(loss.mean()), "p_open": float((~win & ~loss).mean()),
        "ev_pct": float(pnl.mean()), "ev_R": float(pnl.mean() / sl), "p5": float(np.percentile(pnl, 5)),
        "fan": np.percentile(paths, [5, 25, 50, 75, 95], axis=0),
    }


# ----------------------------------------------------------------------------
# 5) KARAR + RİSK
# ----------------------------------------------------------------------------
def decide(ind, news, mc):
    tech = ind["score"] / 100
    mc_edge = np.tanh((mc["long"]["ev_R"] - mc["short"]["ev_R"]) * 2)
    combo = 0.5 * tech + 0.2 * news["score"] + 0.3 * mc_edge
    reasons = []
    if news["upcoming"]:
        return "BEKLE", combo, ["48 saat içinde bilanço/önemli olay var: sonucu beklemeden pozisyon açma."]
    if combo >= 0.25 and mc["long"]["ev_R"] > 0 and mc["long_n"]["ev_R"] > -0.05:
        sig = "AL"
    elif combo <= -0.25 and mc["short"]["ev_R"] > 0 and mc["short_n"]["ev_R"] > -0.05:
        sig = "SAT"
    else:
        sig = "BEKLE"
        reasons.append("Teknik, haber ve simülasyon yeterince aynı yönü göstermiyor.")
    return sig, combo, reasons


def risk_checks(sig, ind, news, mcs, sl, tp, risk_pct):
    side = "long" if sig == "AL" else "short"
    m = mcs[side]
    return [
        ("Stop mesafesi ≤ %5", sl <= 0.05 + 1e-9),
        (f"Risk/Ödül ≥ 1:2  (1:{tp / sl:.1f})", tp / sl >= 2),
        ("Beklenen değer pozitif", m["ev_R"] > 0),
        ("Nötr (şans) testinde ciddi kayıp yok", mcs[side + "_n"]["ev_R"] > -0.05),
        ("48 saat içinde bilanço yok", not news["upcoming"]),
        ("Haber yönü ters değil", (news["score"] >= -0.3) if side == "long" else (news["score"] <= 0.3)),
        ("Hesap riski ≤ %5", risk_pct <= 0.05 + 1e-9),
    ]


# ----------------------------------------------------------------------------
# GRAFİKLER
# ----------------------------------------------------------------------------
def price_chart(df, entry, sl_px, tp_px, sig):
    d = df.iloc[-180:]
    fig = go.Figure(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Fiyat"))
    for w, col in [(20, "#f59e0b"), (50, "#3b82f6"), (200, "#a855f7")]:
        fig.add_trace(go.Scatter(x=d.index, y=df.Close.rolling(w).mean().iloc[-180:], name=f"SMA{w}",
                                 line=dict(width=1.3, color=col)))
    if sig in ("AL", "SAT"):
        for y, name, col in [(entry, "Giriş", "#64748b"), (sl_px, "Stop", "#dc2626"), (tp_px, "Kâr al", "#16a34a")]:
            fig.add_hline(y=y, line_dash="dash", line_color=col, annotation_text=f"{name} {y:,.4g}")
    fig.update_layout(height=380, margin=dict(l=8, r=8, t=24, b=8), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.08))
    return fig


def fan_chart(fan, entry, sl, tp, side):
    x = np.arange(1, fan.shape[1] + 1)
    p = fan * entry
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=p[4], line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=p[0], fill="tonexty", fillcolor="rgba(59,130,246,.15)",
                             line=dict(width=0), name="%5–%95"))
    fig.add_trace(go.Scatter(x=x, y=p[3], line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=p[1], fill="tonexty", fillcolor="rgba(59,130,246,.30)",
                             line=dict(width=0), name="%25–%75"))
    fig.add_trace(go.Scatter(x=x, y=p[2], line=dict(color="#1d4ed8"), name="Medyan"))
    sl_px = entry * (1 - sl) if side == "long" else entry * (1 + sl)
    tp_px = entry * (1 + tp) if side == "long" else entry * (1 - tp)
    fig.add_hline(y=sl_px, line_dash="dash", line_color="#dc2626", annotation_text="Stop")
    fig.add_hline(y=tp_px, line_dash="dash", line_color="#16a34a", annotation_text="Kâr al")
    fig.update_layout(height=300, margin=dict(l=8, r=8, t=24, b=8), xaxis_title="İşlem günü",
                      legend=dict(orientation="h", y=1.1))
    return fig


# ----------------------------------------------------------------------------
# ARAYÜZ
# ----------------------------------------------------------------------------
st.markdown("""
<style>
.sig{border-radius:14px;padding:14px 18px;color:#fff;font-weight:800;font-size:28px;text-align:center}
.sig.AL{background:#15803d}.sig.SAT{background:#b91c1c}.sig.BEKLE{background:#475569}
.sub{font-size:13px;font-weight:500;opacity:.9}
</style>""", unsafe_allow_html=True)

st.title("Trade Makinesi")
st.caption("Tara → haber/bilanço → 10.000 simülasyon → AL / SAT → stop, kâr al ve risk. "
           "Analiz aracıdır, emir göndermez; yatırım tavsiyesi değildir.")
if DEMO:
    st.warning("DEMO modu: sentetik veri kullanılıyor.")

with st.sidebar:
    st.header("Risk ayarları")
    account = st.number_input("Hesap büyüklüğü", min_value=100.0, value=10_000.0, step=500.0)
    risk_pct = st.slider("İşlem başına hesap riski (%)", 0.5, 5.0, 2.0, 0.5) / 100
    sl_max = st.slider("En fazla stop mesafesi (%)", 1.0, 5.0, 5.0, 0.5) / 100
    tp_min, tp_max = st.slider("Kâr al aralığı (%)", 3.0, 25.0, (10.0, 15.0), 0.5)
    horizon = st.slider("Simülasyon süresi (işlem günü)", 10, 120, 40, 5)
    top_n = st.slider("Derin analize alınacak aday sayısı", 3, 12, 6)
    st.caption("Kâr al, ürünün oynaklığına göre aralık içinde otomatik seçilir. "
               "Düşük oynaklıklı ürünlerde (döviz gibi) %10-15 hedefe ulaşma olasılığı düşük çıkar.")

market = st.segmented_control("Hangi piyasaya gireceksin?", list(MARKETS) + ["Kendi sembollerim"],
                              default="Nasdaq / ABD hisse")
custom = ""
if market == "Kendi sembollerim":
    custom = st.text_input("Semboller (virgülle)", "BTC-USD, GC=F, THYAO.IS, NVDA, EURUSD=X",
                           help="Yahoo Finance sembolleri: BIST için .IS, kripto için -USD, döviz için =X, vadeli için =F")

run = st.button("Taramayı başlat", type="primary", width="stretch", disabled=market is None)

if run:
    tickers = [t.strip().upper() for t in custom.split(",") if t.strip()] if market == "Kendi sembollerim" \
        else MARKETS[market]
    with st.spinner(f"{len(tickers)} enstrüman indiriliyor..."):
        hist = fetch_history(tuple(tickers))
    if not hist:
        st.error("Veri alınamadı. İnternet bağlantısını ve sembolleri kontrol et.")
        st.stop()

    rows = []
    for t, df in hist.items():
        try:
            rows.append({"t": t, **indicators(df)})
        except Exception:
            continue
    scan = pd.DataFrame(rows).sort_values("score", ascending=False)

    cand = pd.concat([scan.head(math.ceil(top_n / 2)), scan.tail(top_n // 2)]).drop_duplicates("t")
    cand = cand.reindex(cand.score.abs().sort_values(ascending=False).index)

    results = []
    bar = st.progress(0.0, "Haberler ve 10.000'lik simülasyonlar çalışıyor...")
    for k, (_, row) in enumerate(cand.iterrows()):
        t = row["t"]
        ind = row.to_dict()
        sl, tp = levels(ind, sl_max, tp_min / 100, tp_max / 100)
        close = hist[t]["Close"]
        mcs = {
            "long": monte_carlo(close, "long", sl, tp, horizon),
            "short": monte_carlo(close, "short", sl, tp, horizon),
            "long_n": monte_carlo(close, "long", sl, tp, horizon, neutral=True),
            "short_n": monte_carlo(close, "short", sl, tp, horizon, neutral=True),
        }
        news = analyze_news(t)
        sig, combo, reasons = decide(ind, news, mcs)
        results.append({"t": t, "ind": ind, "sl": sl, "tp": tp, "mcs": mcs, "news": news,
                        "sig": sig, "combo": combo, "reasons": reasons})
        bar.progress((k + 1) / len(cand), f"{nice(t)} tamamlandı")
    bar.empty()
    st.session_state.update(scan=scan, results=results, hist=hist, market=market)

if "scan" in st.session_state:
    scan, results, hist = st.session_state.scan, st.session_state.results, st.session_state.hist

    # --- ADIM 1: TARAMA TABLOSU ---
    st.subheader(f"1 · Tarama: {len(scan)} enstrüman")
    up, dn = (scan.label == "Yükseliş").sum(), (scan.label == "Düşüş").sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Yükseliş trendi", up)
    c2.metric("Düşüş trendi", dn)
    c3.metric("Kararsız", len(scan) - up - dn)
    table = pd.DataFrame({
        "Sembol": scan.t.map(nice), "Fiyat": scan["last"], "Trend skoru": scan.score.round(0),
        "Durum": scan.label, "RSI": scan.rsi.round(0), "1 ay %": scan.m1 * 100, "3 ay %": scan.m3 * 100,
        "Yıllık oynaklık %": scan.vol_ann * 100,
    })
    st.dataframe(table, hide_index=True, width="stretch", height=360, column_config={
        "Fiyat": st.column_config.NumberColumn(format="%.4g"),
        "Trend skoru": st.column_config.ProgressColumn(min_value=-100, max_value=100, format="%d"),
        "1 ay %": st.column_config.NumberColumn(format="%.1f"),
        "3 ay %": st.column_config.NumberColumn(format="%.1f"),
        "Yıllık oynaklık %": st.column_config.NumberColumn(format="%.0f"),
    })

    # --- ADIM 2-5: ADAYLAR ---
    st.subheader("2–5 · Adaylar: haber, simülasyon, sinyal ve risk")
    for r in results:
        t, ind, sl, tp, mcs, news, sig = r["t"], r["ind"], r["sl"], r["tp"], r["mcs"], r["news"], r["sig"]
        entry = ind["last"]
        side = "long" if sig != "SAT" else "short"
        if sig == "SAT":
            sl_px, tp_px = entry * (1 + sl), entry * (1 - tp)
        else:
            sl_px, tp_px = entry * (1 - sl), entry * (1 + tp)
        units = account * risk_pct / (entry * sl)
        notional = units * entry
        m = mcs[side]

        with st.container(border=True):
            a, b = st.columns([1, 3])
            with a:
                st.markdown(f'<div class="sig {sig}">{sig}<div class="sub">{nice(t)}</div></div>',
                            unsafe_allow_html=True)
                st.caption(f"Birleşik skor {r['combo']:+.2f} · Trend {ind['score']:+.0f}")
            with b:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Giriş", f"{entry:,.4g}")
                k2.metric("Stop", f"{sl_px:,.4g}", f"{'-' if side == 'long' else '+'}{sl * 100:.1f}%",
                          delta_color="off")
                k3.metric("Kâr al", f"{tp_px:,.4g}", f"{'+' if side == 'long' else '-'}{tp * 100:.1f}%",
                          delta_color="off")
                k4.metric("Kâr al olasılığı", f"%{m['p_tp'] * 100:.0f}", f"Stop %{m['p_sl'] * 100:.0f}",
                          delta_color="off")
                if not math.isnan(m["d_tp_avg"]):
                    st.info(f"Hedefe ulaşan senaryolarda ortalama **{m['d_tp_avg']:.0f} işlem günü** "
                            f"(≈ {m['d_tp_avg'] * 7 / 5:.0f} takvim günü) sürdü. Yarısı {m['d_tp_med']:.0f} günde, "
                            f"en hızlı %25'i {m['d_tp_fast']:.0f} günde hedefe vardı. "
                            f"Stopa takılanlar ortalama {m['d_sl_avg']:.0f}. günde stop oldu.")
                else:
                    st.info(f"{horizon} işlem günü içinde hedefe ulaşan senaryo çıkmadı.")
                for reason in r["reasons"]:
                    st.caption("• " + reason)

            if sig in ("AL", "SAT"):
                if st.button(f"{sig} emrini hazırla · {nice(t)}", key=f"btn_{t}", type="primary"):
                    st.session_state[f"ticket_{t}"] = True
                if st.session_state.get(f"ticket_{t}"):
                    st.code(
                        f"{sig} {t}\nGiriş   : {entry:,.6g}\nStop    : {sl_px:,.6g}  ({sl * 100:.1f}%)\n"
                        f"Kâr al  : {tp_px:,.6g}  ({tp * 100:.1f}%)\nMiktar  : {units:,.4f} birim "
                        f"(≈ {notional:,.0f} nominal)\nRisk    : {account * risk_pct:,.0f} (hesabın %{risk_pct * 100:.1f}'i)\n"
                        f"R/Ö     : 1:{tp / sl:.1f}", language="text")
                    st.caption("Bu emri aracı kurumuna kendin gir. Vadeli/CFD/forex'te lot ve kontrat büyüklüğü "
                               "kuruma göre değişir; miktarı kurumunun kontrat büyüklüğüne bölerek lota çevir.")

            with st.expander("Detay: grafik, 10.000 simülasyon, haberler, risk kontrolü"):
                st.plotly_chart(price_chart(hist[t], entry, sl_px, tp_px, sig), width="stretch")

                st.markdown(f"**10.000 senaryo · {horizon} işlem günü**")
                sim = pd.DataFrame([
                    ["AL · geçmiş davranış", mcs["long"]], ["AL · nötr (şans)", mcs["long_n"]],
                    ["SAT · geçmiş davranış", mcs["short"]], ["SAT · nötr (şans)", mcs["short_n"]],
                ], columns=["Senaryo", "m"])
                st.dataframe(pd.DataFrame({
                    "Senaryo": sim.Senaryo,
                    "Kâr al %": [x["p_tp"] * 100 for x in sim.m],
                    "Stop %": [x["p_sl"] * 100 for x in sim.m],
                    "Süre doldu %": [x["p_open"] * 100 for x in sim.m],
                    "Hedefe ort. gün": [x["d_tp_avg"] for x in sim.m],
                    "Beklenen değer (R)": [x["ev_R"] for x in sim.m],
                    "En kötü %5 (%)": [x["p5"] * 100 for x in sim.m],
                }), hide_index=True, width="stretch", column_config={
                    c: st.column_config.NumberColumn(format="%.1f") for c in
                    ["Kâr al %", "Stop %", "Süre doldu %", "En kötü %5 (%)"]
                } | {"Hedefe ort. gün": st.column_config.NumberColumn(format="%.0f")} | {"Beklenen değer (R)": st.column_config.NumberColumn(format="%+.2f")})
                st.plotly_chart(fan_chart(m["fan"], entry, sl, tp, side), width="stretch")

                st.markdown(f"**Haberler (son 48 saat) · yorum: {news['method']} · skor {news['score']:+.2f}**")
                if news["summary"]:
                    st.write(news["summary"])
                if news["upcoming"]:
                    for name, d in news["upcoming"]:
                        st.error(f"Önümüzdeki 48 saat: {name} · {d:%d.%m.%Y}")
                if news["recent"]:
                    for i in news["recent"][:8]:
                        when = i["time"].astimezone().strftime("%d.%m %H:%M")
                        line = f"{when} · {i['src']} — {i['title']}"
                        st.markdown(f"- [{line}]({i['link']})" if i["link"] else f"- {line}")
                else:
                    st.caption("Son 48 saatte bu sembol için haber bulunamadı.")

                if sig in ("AL", "SAT"):
                    st.markdown("**Risk kontrolü**")
                    for label, ok in risk_checks(sig, ind, news, mcs, sl, tp, risk_pct):
                        st.write(("✅ " if ok else "❌ ") + label)

    st.divider()
    st.caption("Notlar: Simülasyon son 1 yılın günlük getirilerinden 5 günlük bloklarla yeniden örnekleme yapar; "
               "'nötr' satırı tarihsel trendi çıkarıp saf oynaklığı test eder. Stop/kâr al kapanış fiyatıyla "
               "kontrol edilir, gün içi iğneler gerçekte stopu daha sık tetikleyebilir. Haber taraması Yahoo "
               "Finance başlıklarıyla sınırlıdır; makro veriler (Fed, enflasyon) ayrıca takip edilmelidir.")
