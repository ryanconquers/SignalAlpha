import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="SignalAlpha", layout="wide")

st.markdown("""
<style>
.block-container { max-width: 1240px; padding-top: 3rem; }
h1 { font-size: 2.4rem !important; letter-spacing: -.02em; }
h2, h3 { letter-spacing: -.01em; }
[data-testid="stMetric"] { border-top: 2px solid #1b1730; padding-top: .7rem; }
[data-testid="stMetricLabel"] p { font-size: .95rem; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar Navigation ────────────────────────────────────────────────────────
STOCKS_PAGE, EVENTS_PAGE = "Stock cycles", "Event study"
st.sidebar.title("SignalAlpha")
page = st.sidebar.radio("Page", [STOCKS_PAGE, EVENTS_PAGE], label_visibility="collapsed")

# ── Chart style ───────────────────────────────────────────────────────────────
BEFORE, AFTER, INK, SOFT = "#5b3fd6", "#d9580d", "#1b1730", "#6a667a"
SERIES = ["#5b3fd6", "#d9580d", "#00845f", "#b0307f", "#2a6fdb", "#8a6100"]


def draw(fig, x_title, y_title, height=340):
    """Give every chart the same look, then show it."""
    fig.update_layout(
        height=height, template="plotly_white", margin=dict(t=30, b=10, l=10, r=10),
        font=dict(size=14, color=INK), hovermode="x unified",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None),
    )
    fig.update_xaxes(title=x_title, showgrid=False, linecolor="#c9c6d6", ticks="")
    fig.update_yaxes(title=y_title, gridcolor="#eceaf3", zerolinecolor="#c9c6d6")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def line(x, y, name, color, width=2, **more):
    return go.Scatter(x=x, y=y, name=name, line=dict(color=color, width=width), **more)


# ════════════════════════════════════════════════════════════════════════════════
# SHARED HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════════

def compute_returns(prices):
    """Log returns from a pandas Series → numpy float64 array."""
    arr = prices.squeeze().dropna().astype(np.float64)
    r = np.log(arr / arr.shift(1)).dropna().values.astype(np.float64)
    return r

def fft_spectrum(returns):
    """Positive-frequency FFT freqs and magnitudes."""
    fft = np.fft.fft(returns)
    freqs = np.fft.fftfreq(len(fft))
    mask = freqs > 0
    return freqs[mask].astype(np.float64), np.abs(fft)[mask].astype(np.float64)

def dominant_cycle(freqs, mags):
    """Mean of top-5 dominant cycle lengths in days."""
    peak_idx = np.argsort(mags)[-5:]
    cycles = [round(1.0 / float(freqs[i]), 1) for i in peak_idx if float(freqs[i]) > 0.001]
    return round(float(np.mean(cycles)), 1) if cycles else None

def noise_and_signal(returns):
    """Returns (noise_level, signal_level) from FFT magnitude halves."""
    fft = np.fft.fft(returns)
    mags = np.abs(fft)
    mid = len(mags) // 2
    return float(np.mean(mags[mid:])), float(np.mean(mags[:mid]))

def filtered_trend(returns, cutoff=0.1, window=10):
    """Low-pass filter + moving-average trend. Returns (signal, trend) arrays."""
    fft = np.fft.fft(returns)
    freqs = np.fft.fftfreq(len(fft))
    fft_f = fft.copy()
    fft_f[np.abs(freqs) > cutoff] = 0
    sig = np.real(np.fft.ifft(fft_f)).astype(np.float64)
    trend = np.convolve(sig, np.ones(window) / window, mode='same').astype(np.float64)
    return sig, trend

def trend_direction(trend):
    slope = float(trend[-1]) - float(trend[0])
    return "Up" if slope > 0 else ("Down" if slope < 0 else "Flat")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Real prices from Yahoo Finance
# ════════════════════════════════════════════════════════════════════════════════

if page == STOCKS_PAGE:

    st.title("Do these stocks move in cycles?")
    st.write("Two years of daily prices from Yahoo Finance, split into waves of different lengths.")

    STOCK_LIST = [
        "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
        "ICICIBANK.NS", "SBIN.NS", "AAPL", "MSFT", "GOOGL", "AMZN"
    ]

    tickers = st.sidebar.multiselect("Stocks", STOCK_LIST, default=["RELIANCE.NS"])
    cutoff  = st.sidebar.slider("Highest frequency to keep", 0.01, 0.5, 0.1, help="Lower values remove more of the fast, noisy movement.")

    if not tickers:
        st.info("Choose at least one stock on the left.")
        st.stop()

    # Fetch data. Skip any stock with too few prices to analyse.
    closes = {}
    with st.spinner("Getting prices…"):
        for ticker in tickers:
            data = yf.download(ticker, period="2y", interval="1d", auto_adjust=True, progress=False)
            prices = data["Close"].squeeze().dropna().astype(np.float64) if len(data) else pd.Series(dtype=np.float64)
            if len(prices) >= 10:
                closes[ticker] = prices
            else:
                st.warning(f"No prices came back for {ticker}. Check your connection and try again.")
    if not closes:
        st.stop()

    colors = {ticker: SERIES[i % len(SERIES)] for i, ticker in enumerate(closes)}

    st.subheader("Price")
    st.caption("Every stock starts at 100, so they can be compared.")
    fig = go.Figure([line(p.index, p.values / p.values[0] * 100, t, colors[t]) for t, p in closes.items()])
    fig.update_traces(hovertemplate="%{y:.1f}")
    draw(fig, None, "Start = 100")

    st.subheader("Which cycles stand out?")
    st.caption("A tall peak means a cycle of that length. The dots mark the five strongest for each stock.")
    fig, rows = go.Figure(), []
    for ticker, prices in closes.items():
        returns = compute_returns(prices)
        freqs, mags = fft_spectrum(returns)
        top = np.argsort(mags)[-5:]
        fig.add_trace(line(freqs, mags, ticker, colors[ticker], 1.5, opacity=0.6, customdata=1 / freqs, hovertemplate="%{customdata:.1f} days"))
        fig.add_trace(go.Scatter(x=freqs[top], y=mags[top], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=10, color=colors[ticker], line=dict(color="white", width=2))))
        noise, signal = noise_and_signal(returns)
        rows.append({
            "Stock": ticker,
            "Average of the top cycles": f"{dominant_cycle(freqs, mags)} days",
            "Smoothed trend": trend_direction(filtered_trend(returns, cutoff)[1]),
            "Daily volatility": f"{np.std(returns) * 100:.2f}%",
            "Noise level": f"{noise:.3f}",
        })
    draw(fig, "Cycles per day", "Strength")

    st.subheader("Returns with the noise removed")
    fig = go.Figure()
    for ticker, prices in closes.items():
        _, trend = filtered_trend(compute_returns(prices), cutoff)
        fig.add_trace(line(prices.index[1:], trend, ticker, colors[ticker], hovertemplate="%{y:.3%}"))
    fig.update_yaxes(tickformat=".1%")
    draw(fig, None, "Smoothed daily return")

    st.subheader("Summary")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("The strongest wave in any data looks like a cycle, even in pure noise. This is not trading advice.")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Event study on simulated prices (each asset behaves differently)
# ════════════════════════════════════════════════════════════════════════════════

else:
    st.title("What does a shock do to the cycles?")
    st.info("The events are real, but these prices are simulated. Each asset is given its own typical reaction.")

    # ── Asset profiles: UNIQUE cyclical patterns for each asset ─────────────────────
    ASSET_PROFILES = {
        "Oil ETF (USO)": dict(
            base_price=75.0, drift=0.0003, base_vol=0.018,
            shock_jump=0.12, shock_vol=0.055, recovery=0.65,
            cycle_before=22, cycle_after=8, vol_style="spiky",
            desc="Oil spikes on war fears, then volatile recovery",
            color="#f97316"
        ),
        "Gold ETF (GLD)": dict(
            base_price=185.0, drift=0.0002, base_vol=0.008,
            shock_jump=0.06, shock_vol=0.020, recovery=0.35,
            cycle_before=30, cycle_after=15, vol_style="smooth",
            desc="Gold gradually rises as safe haven",
            color="#facc15"
        ),
        "Lockheed Martin (LMT)": dict(
            base_price=460.0, drift=0.0004, base_vol=0.012,
            shock_jump=0.09, shock_vol=0.018, recovery=0.15,
            cycle_before=18, cycle_after=12, vol_style="step_up",
            desc="Defence stocks jump and stay elevated",
            color="#60a5fa"
        ),
        "Raytheon Technologies (RTX)": dict(
            base_price=100.0, drift=0.00035, base_vol=0.011,
            shock_jump=0.08, shock_vol=0.022, recovery=0.20,
            cycle_before=20, cycle_after=10, vol_style="pulse",
            desc="Defence contractor with sustained post-war demand",
            color="#818cf8"
        ),
        "Crude Oil Futures (CL=F)": dict(
            base_price=82.0, drift=0.0001, base_vol=0.022,
            shock_jump=0.18, shock_vol=0.065, recovery=0.80,
            cycle_before=25, cycle_after=5, vol_style="explosive",
            desc="Extreme volatility, sharp price spikes",
            color="#fb923c"
        ),
        "S&P 500 ETF (SPY)": dict(
            base_price=510.0, drift=0.0005, base_vol=0.009,
            shock_jump=-0.045, shock_vol=0.032, recovery=0.45,
            cycle_before=35, cycle_after=20, vol_style="dip_recovery",
            desc="Initial selloff followed by recovery",
            color="#34d399"
        ),
        "India NIFTY (NIFTYBEES.NS)": dict(
            base_price=220.0, drift=0.00045, base_vol=0.010,
            shock_jump=-0.035, shock_vol=0.028, recovery=0.55,
            cycle_before=28, cycle_after=18, vol_style="mild_dip",
            desc="Moderate impact, quicker recovery",
            color="#f472b6"
        ),
    }

    WAR_EVENTS = {
        "Iran Drone Attack (Apr 13 2024)": dict(
            date="2024-04-13",
            desc="Iran launched ~300 drones & missiles toward Israel — first direct attack from Iranian soil.",
            seed=42,
            severity=0.9
        ),
        "Israel Retaliation (Apr 19 2024)": dict(
            date="2024-04-19",
            desc="Israel struck Iranian air-defense radar near Isfahan — limited but symbolic escalation.",
            seed=77,
            severity=0.6
        ),
        "Iran Missiles at Israel (Oct 1 2024)": dict(
            date="2024-10-01",
            desc="Iran fired ~180 ballistic missiles at Israel — largest single missile barrage in history.",
            seed=13,
            severity=1.0
        ),
        "Israel Strikes Iran (Oct 26 2024)": dict(
            date="2024-10-26",
            desc="Israel conducted precision air strikes on Iranian military sites and air-defense systems.",
            seed=99,
            severity=0.75
        ),
    }

    # ── Sidebar Controls ───────────────────────────────────────────────────────
    selected_asset = st.sidebar.selectbox("Asset", list(ASSET_PROFILES.keys()))
    selected_event = st.sidebar.selectbox("Event", list(WAR_EVENTS.keys()))
    war_cutoff     = st.sidebar.slider("Highest frequency to keep", 0.01, 0.5, 0.1, key="war_cutoff")

    profile    = ASSET_PROFILES[selected_asset]
    event_info = WAR_EVENTS[selected_event]
    war_date   = datetime.strptime(event_info["date"], "%Y-%m-%d")
    
    # Apply severity scaling to shock
    severity = event_info["severity"]
    scaled_shock = profile["shock_jump"] * severity

    # ── Synthetic Price Generator with UNIQUE behavior per asset ─────────────────
    def generate_unique_prices(profile, war_date, severity, n_before=126, n_after=126, seed=42):
        """
        Generates price series with UNIQUE characteristics for each asset type.
        Different cycle lengths, volatility patterns, and shock responses.
        """
        rng = np.random.default_rng(seed)
        
        cycle_before = profile["cycle_before"]
        cycle_after = profile["cycle_after"]
        vol_style = profile["vol_style"]
        
        # --- BEFORE WAR (stable regime with asset-specific cycle) ---
        t_b = np.arange(n_before)
        ret_b = rng.normal(profile["drift"], profile["base_vol"], n_before)
        
        # Asset-specific cycle before war
        if "Oil" in selected_asset or "Crude" in selected_asset:
            ret_b += 0.005 * np.sin(2 * np.pi * t_b / cycle_before)
        elif "Gold" in selected_asset:
            ret_b += 0.002 * np.sin(2 * np.pi * t_b / cycle_before)  # smoother
        elif "Lockheed" in selected_asset or "Raytheon" in selected_asset:
            ret_b += 0.003 * np.sin(2 * np.pi * t_b / cycle_before)
        elif "S&P" in selected_asset:
            ret_b += 0.0025 * np.sin(2 * np.pi * t_b / cycle_before)
        else:  # NIFTY
            ret_b += 0.003 * np.sin(2 * np.pi * t_b / cycle_before)
        
        # Add small random walk component
        ret_b += rng.normal(0, 0.001, n_before)
        
        prices_b = [profile["base_price"]]
        for r in ret_b:
            prices_b.append(prices_b[-1] * np.exp(r))
        prices_b = np.array(prices_b[1:], dtype=np.float64)
        
        # --- AFTER WAR (disrupted regime with asset-specific chaos) ---
        t_a = np.arange(n_after)
        decay = np.exp(-t_a / (n_after * profile["recovery"]))
        vol_a = profile["base_vol"] + (profile["shock_vol"] - profile["base_vol"]) * decay
        
        ret_a = rng.normal(profile["drift"] * 0.2, vol_a, n_after)
        ret_a[0] += scaled_shock  # shock on day 0
        
        # Asset-specific post-war cycle (different from pre-war)
        if "Oil" in selected_asset or "Crude" in selected_asset:
            ret_a += 0.008 * np.sin(2 * np.pi * t_a / cycle_after) * decay
        elif "Gold" in selected_asset:
            ret_a += 0.003 * np.sin(2 * np.pi * t_a / cycle_after) * decay
        elif "Lockheed" in selected_asset or "Raytheon" in selected_asset:
            ret_a += 0.004 * np.sin(2 * np.pi * t_a / cycle_after) * decay
            # Add step-up pattern for defence stocks
            step_up = 0.0003 * np.minimum(t_a, 60)
            ret_a += step_up
        elif "S&P" in selected_asset:
            ret_a += 0.0035 * np.sin(2 * np.pi * t_a / cycle_after) * decay
            # Add V-shaped recovery pattern
            v_shape = -0.001 * np.exp(-t_a / 30) + 0.001
            ret_a += v_shape
        else:  # NIFTY
            ret_a += 0.003 * np.sin(2 * np.pi * t_a / cycle_after) * decay
        
        # Add chaos for high-severity events
        if severity > 0.8:
            chaos = rng.normal(0, 0.005, n_after) * (1 - decay)
            ret_a += chaos
        
        prices_a = [prices_b[-1]]
        for r in ret_a:
            prices_a.append(prices_a[-1] * np.exp(r))
        prices_a = np.array(prices_a[1:], dtype=np.float64)
        
        # Date indices (business days)
        idx_b = pd.bdate_range(end=war_date - timedelta(days=1), periods=n_before)
        idx_a = pd.bdate_range(start=war_date, periods=n_after)
        
        s_b = pd.Series(prices_b, index=idx_b)
        s_a = pd.Series(prices_a, index=idx_a)
        s_all = pd.concat([s_b, s_a])
        return s_b, s_a, s_all

    # Generate
    prices_before, prices_after, prices_all = generate_unique_prices(
        profile, war_date, severity, seed=event_info["seed"]
    )

    ret_before = compute_returns(prices_before)
    ret_after  = compute_returns(prices_after)

    fb_freqs, fb_mags = fft_spectrum(ret_before)
    fa_freqs, fa_mags = fft_spectrum(ret_after)

    noise_b, signal_b = noise_and_signal(ret_before)
    noise_a, signal_a = noise_and_signal(ret_after)

    cycle_b = dominant_cycle(fb_freqs, fb_mags)
    cycle_a = dominant_cycle(fa_freqs, fa_mags)

    sig_b, trend_b = filtered_trend(ret_before, war_cutoff)
    sig_a, trend_a = filtered_trend(ret_after,  war_cutoff)

    dir_b = trend_direction(trend_b)
    dir_a = trend_direction(trend_a)

    noise_change_pct = ((noise_a - noise_b) / noise_b * 100) if noise_b != 0 else 0
    vol_b, vol_a = float(np.std(ret_before)) * 100, float(np.std(ret_after)) * 100

    # ── What happened ──────────────────────────────────────────────────────────
    st.subheader(f"{selected_asset}")
    st.write(f"{event_info['desc']} In this simulation: {profile['desc'][0].lower()}{profile['desc'][1:]}.")

    # ── Before and after in numbers ────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average top cycle, after", f"{cycle_a} days", f"{cycle_a - cycle_b:+.1f} days", delta_color="off")
    c2.metric("Noise level, after", f"{noise_a:.3f}", f"{noise_change_pct:+.0f}%", delta_color="inverse")
    c3.metric("Daily volatility, after", f"{vol_a:.2f}%", f"{vol_a - vol_b:+.2f} points", delta_color="inverse")
    c4.metric("Smoothed trend, after", dir_a, f"{dir_b} before", delta_color="off", delta_arrow="off")

    # ── Price and returns ──────────────────────────────────────────────────────
    def split_chart(before, after, fmt):
        """One line in two colours, with a marker on the day of the event."""
        fig = go.Figure([
            line(before.index, before.values, "Before", BEFORE, hovertemplate=fmt),
            line(after.index, after.values, "After", AFTER, hovertemplate=fmt),
        ])
        fig.add_shape(type="line", x0=war_date, x1=war_date, y0=0, y1=1, yref="paper", line=dict(color=INK, width=1, dash="dash"))
        fig.add_annotation(x=war_date, y=1, yref="paper", text="Event", showarrow=False, xanchor="left", xshift=6, font=dict(color=INK))
        return fig

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Price")
        draw(split_chart(prices_before, prices_after, "%{y:.2f}"), None, "Simulated price")
    with right:
        st.subheader("Daily returns")
        returns_all = pd.Series(compute_returns(prices_all), index=prices_all.index[1:])
        fig = split_chart(returns_all[returns_all.index < war_date], returns_all[returns_all.index >= war_date], "%{y:.2%}")
        fig.update_yaxes(tickformat=".0%")
        draw(fig, None, "Log return")

    # ── Spectrum and trend ─────────────────────────────────────────────────────
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Strength of each cycle")
        fig = go.Figure([
            line(fb_freqs, fb_mags, "Before", BEFORE, customdata=1 / fb_freqs, hovertemplate="%{y:.2f}, %{customdata:.1f} days"),
            line(fa_freqs, fa_mags, "After", AFTER, customdata=1 / fa_freqs, hovertemplate="%{y:.2f}, %{customdata:.1f} days"),
        ])
        draw(fig, "Cycles per day", "Strength")
    with right:
        st.subheader("Returns with the noise removed")
        days = np.arange(len(trend_b))
        fig = go.Figure([
            line(days, trend_b, "Before", BEFORE, hovertemplate="%{y:.2%}"),
            line(np.arange(len(trend_a)), trend_a, "After", AFTER, hovertemplate="%{y:.2%}"),
        ])
        fig.update_yaxes(tickformat=".1%")
        draw(fig, "Trading days in each period", "Smoothed return")

    # ── In words ───────────────────────────────────────────────────────────────
    st.subheader("In words")
    if noise_change_pct > 0:
        size = "much noisier" if noise_change_pct > 20 else "slightly noisier"
        change = f"The simulated price became {size} after the event ({noise_change_pct:+.0f}%)."
    else:
        change = f"The simulated price did not become noisier after the event ({noise_change_pct:+.0f}%)."
    st.write(f"{change} The average of its strongest cycles went from {cycle_b} to {cycle_a} days.")
    st.caption("The analysis is real, but the prices are made up. This says nothing about how the asset really moved.")
