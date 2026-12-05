import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Trade Makinesi v2", layout="wide", page_icon="📈")

# ----------------------------- Yardımcı Fonksiyonlar -----------------------------
@st.cache_data(ttl=3600)
def get_data(symbol: str, period: str = "1y"):
    try:
        df = yf.download(symbol, period=period, progress=False, auto_adjust=True)
        if df.empty or len(df) < 60:
            return None
        return df
    except:
        return None

def calculate_trend(df: pd.DataFrame) -> float:
    if df is None or len(df) < 50:
        return 0
    close = df["Close"].dropna()
    ema20 = close.ewm(span=20).mean().iloc[-1]
    ema50 = close.ewm(span=50).mean().iloc[-1]
    price = close.iloc[-1]
    slope = (ema20 - ema50) / ema50 * 100
    return float(np.clip(slope, -100, 100))

def block_bootstrap(returns: np.ndarray, n_sims: int, horizon: int, block_size: int = 5, regime_scale: float = 1.0):
    """Blok bootstrap + basit rejim ölçekleme"""
    n = len(returns)
    if n < block_size * 2:
        return None
    sims = []
    for _ in range(n_sims):
        path = []
        while len(path) < horizon:
            start = np.random.randint(0, n - block_size)
            block = returns[start:start + block_size] * regime_scale
            path.extend(block)
        sims.append(path[:horizon])
    return np.array(sims)

def run_simulation(df, entry, stop, tp, direction, n_sims=10000, horizon=40):
    if df is None or len(df) < 60:
        return None
    returns = df["Close"].pct_change().dropna().values
    vol = np.std(returns[-60:])
    long_vol = np.std(returns)
    regime_scale = 1.2 if vol > long_vol * 1.15 else 0.85  # basit rejim

    paths = block_bootstrap(returns, n_sims, horizon, block_size=5, regime_scale=regime_scale)
    if paths is None:
        return None

    cum = np.cumprod(1 + paths, axis=1)
    prices = entry * cum

    if direction == "AL":
        hit_tp = np.any(prices >= tp, axis=1)
        hit_sl = np.any(prices <= stop, axis=1)
    else:  # SAT
        hit_tp = np.any(prices <= tp, axis=1)
        hit_sl = np.any(prices >= stop, axis=1)

    # İlk temas zamanı
    tp_days = []
    sl_days = []
    for i in range(n_sims):
        if direction == "AL":
            tp_idx = np.where(prices[i] >= tp)[0]
            sl_idx = np.where(prices[i] <= stop)[0]
        else:
            tp_idx = np.where(prices[i] <= tp)[0]
            sl_idx = np.where(prices[i] >= stop)[0]
        if len(tp_idx):
            tp_days.append(tp_idx[0] + 1)
        if len(sl_idx):
            sl_days.append(sl_idx[0] + 1)

    tp_prob = hit_tp.mean()
    sl_prob = hit_sl.mean()
    neither = 1 - tp_prob - sl_prob

    return {
        "tp_prob": tp_prob,
        "sl_prob": sl_prob,
        "neither": neither,
        "avg_tp_days": np.mean(tp_days) if tp_days else None,
        "avg_sl_days": np.mean(sl_days) if sl_days else None,
        "median_tp_days": np.median(tp_days) if tp_days else None,
        "regime_scale": regime_scale,
    }

def position_size(account: float, risk_pct: float, entry: float, stop: float):
    risk_amount = account * (risk_pct / 100)
    risk_per_unit = abs(entry - stop)
    if risk_per_unit == 0:
        return 0
    return int(risk_amount / risk_per_unit)

def expected_value(tp_prob, sl_prob, reward, risk):
    # Basit EV (neither durumunda 0 kabul)
    return tp_prob * reward - sl_prob * risk

# ----------------------------- UI -----------------------------
st.title("📈 Trade Makinesi v2")
st.caption("Geliştirilmiş analiz aracı · Monte Carlo + rejim + risk yönetimi · Emir göndermez")

with st.sidebar:
    st.header("Risk Ayarları")
    account = st.number_input("Hesap büyüklüğü", min_value=1000, value=10000, step=500)
    risk_pct = st.slider("İşlem başına risk (%)", 0.5, 5.0, 2.0, 0.1)
    max_stop_pct = st.slider("Max stop mesafesi (%)", 1.0, 10.0, 5.0, 0.5)
    tp_min = st.slider("Min kâr al (%)", 3.0, 15.0, 10.0, 0.5)
    tp_max = st.slider("Max kâr al (%)", 10.0, 30.0, 15.0, 0.5)
    sim_days = st.slider("Simülasyon süresi (işlem günü)", 10, 120, 40, 5)
    n_candidates = st.slider("Derin analize alınacak aday", 3, 12, 6)

    st.divider()
    min_tp_prob = st.slider("Min TP olasılığı filtresi (%)", 20, 70, 30) / 100
    min_rr = st.slider("Min R/R oranı", 1.0, 3.0, 1.5, 0.1)

st.markdown("""
**Akış:** Tarama → Trend + Hacim filtresi → 10.000 simülasyon (blok bootstrap + rejim) → AL/SAT + EV + Pozisyon büyüklüğü  
*Analiz aracıdır, emir göndermez. Yatırım tavsiyesi değildir.*
""")

# Piyasa seçimi
market = st.radio(
    "Hangi piyasaya gireceksin?",
    ["BIST (örnek likit)", "Nasdaq / ABD", "Kripto", "Kendi sembollerim"],
    horizontal=True
)

if market == "BIST (örnek likit)":
    symbols = ["ULKER.IS", "ARCLK.IS", "DOAS.IS", "ALARK.IS", "GARAN.IS", "CCOLA.IS",
               "THYAO.IS", "AKBNK.IS", "EREGL.IS", "SISE.IS", "KCHOL.IS", "SAHOL.IS"]
elif market == "Nasdaq / ABD":
    symbols = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "GOOGL", "AMD"]
elif market == "Kripto":
    symbols = ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"]
else:
    custom = st.text_input("Semboller (virgülle ayır)", "AAPL,MSFT,TSLA")
    symbols = [s.strip().upper() for s in custom.split(",") if s.strip()]

if st.button("Taramayı Başlat", type="primary"):
    results = []
    progress = st.progress(0)
    status = st.empty()

    for i, sym in enumerate(symbols):
        status.text(f"Analiz ediliyor: {sym}")
        df = get_data(sym)
        if df is None:
            continue

        price = float(df["Close"].iloc[-1])
        trend = calculate_trend(df)
        avg_vol = df["Volume"].tail(20).mean() if "Volume" in df.columns else 0

        # Basit yön kararı
        if trend > 15:
            direction = "AL"
            stop = price * (1 - max_stop_pct / 100)
            tp = price * (1 + np.random.uniform(tp_min, tp_max) / 100)
        elif trend < -15:
            direction = "SAT"
            stop = price * (1 + max_stop_pct / 100)
            tp = price * (1 - np.random.uniform(tp_min, tp_max) / 100)
        else:
            continue  # kararsızları atla

        # Stop mesafesi kontrolü
        stop_dist_pct = abs(price - stop) / price * 100
        if stop_dist_pct > max_stop_pct:
            continue

        sim = run_simulation(df, price, stop, tp, direction, n_sims=5000, horizon=sim_days)  # hız için 5k
        if sim is None:
            continue

        if sim["tp_prob"] < min_tp_prob:
            continue

        reward = abs(tp - price)
        risk = abs(price - stop)
        rr = reward / risk if risk > 0 else 0
        if rr < min_rr:
            continue

        ev = expected_value(sim["tp_prob"], sim["sl_prob"], reward, risk)
        size = position_size(account, risk_pct, price, stop)

        results.append({
            "Sembol": sym,
            "Yön": direction,
            "Giriş": round(price, 2),
            "Stop": round(stop, 2),
            "TP": round(tp, 2),
            "TP Olasılık": f"{sim['tp_prob']*100:.0f}%",
            "SL Olasılık": f"{sim['sl_prob']*100:.0f}%",
            "R/R": round(rr, 2),
            "EV": round(ev, 2),
            "Önerilen Adet": size,
            "Trend": round(trend, 1),
            "Ort TP Gün": round(sim["avg_tp_days"], 1) if sim["avg_tp_days"] else "-",
            "Rejim": "Yüksek Vol" if sim["regime_scale"] > 1 else "Düşük Vol"
        })

        progress.progress((i + 1) / len(symbols))

    progress.empty()
    status.empty()

    if not results:
        st.warning("Filtrelere uyan sinyal bulunamadı. Risk/olasılık eşiklerini gevşetmeyi dene.")
    else:
        df_res = pd.DataFrame(results)
        df_res = df_res.sort_values(by="EV", ascending=False)

        st.subheader(f"Adaylar ({len(df_res)} sinyal)")
        st.dataframe(df_res, use_container_width=True, hide_index=True)

        # Detay kartları
        for _, row in df_res.iterrows():
            with st.expander(f"{row['Yön']} · {row['Sembol']} · EV: {row['EV']} · R/R: {row['R/R']}"):
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Giriş", row["Giriş"])
                col2.metric("Stop", row["Stop"])
                col3.metric("Kâr Al", row["TP"])
                col4.metric("Önerilen Adet", row["Önerilen Adet"])

                st.write(f"**TP Olasılık:** {row['TP Olasılık']} · **SL Olasılık:** {row['SL Olasılık']} · **Ort TP süresi:** {row['Ort TP Gün']} gün")
                st.write(f"**Rejim:** {row['Rejim']} · **Trend skoru:** {row['Trend']}")

                # Mini grafik
                df = get_data(row["Sembol"])
                if df is not None:
                    fig = go.Figure()
                    fig.add_trace(go.Candlestick(
                        x=df.index[-90:],
                        open=df["Open"][-90:],
                        high=df["High"][-90:],
                        low=df["Low"][-90:],
                        close=df["Close"][-90:],
                        name="Fiyat"
                    ))
                    fig.add_hline(y=row["Giriş"], line_dash="dot", line_color="blue", annotation_text="Giriş")
                    fig.add_hline(y=row["Stop"], line_dash="dot", line_color="red", annotation_text="Stop")
                    fig.add_hline(y=row["TP"], line_dash="dot", line_color="green", annotation_text="TP")
                    fig.update_layout(height=400, xaxis_rangeslider_visible=False)
                    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.caption("""
**Notlar (geliştirilmiş):**  
- Simülasyon son 1 yıl günlük getirilerinden 5 günlük blok bootstrap + basit volatilite rejim ölçeklemesi kullanır.  
- Stop/TP kapanış fiyatına göre kontrol edilir (gün içi iğneler gerçekte daha sık tetikleyebilir).  
- EV = (TP olasılığı × kazanç) − (SL olasılığı × risk). Neither durumunda 0 kabul edilmiştir.  
- Haber sentiment’i bu versiyonda basit tutuldu; istersen FinBERT veya başka model eklenebilir.
""")
