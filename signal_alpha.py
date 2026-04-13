import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime, timedelta

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="SignalAlpha", layout="wide")

st.markdown("""
<style>
body, .main, .block-container { background-color: #0e1117; color: #e8eaf6; }
h1, h2, h3 { color: #e8eaf6; }
.stMetric label { color: #90caf9 !important; font-size: 0.8rem; }
section[data-testid="stSidebar"] { background-color: #12151c; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar Navigation ────────────────────────────────────────────────────────
st.sidebar.title("⚡ SignalAlpha")
page = st.sidebar.radio("Navigate", ["📈 Multi-Stock Analysis", "⚔️ War Impact Analyzer"])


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
    return "Uptrend ↑" if slope > 0 else ("Downtrend ↓" if slope < 0 else "Neutral →")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Multi-Stock Analysis (original, preserved exactly)
# ════════════════════════════════════════════════════════════════════════════════

if page == "📈 Multi-Stock Analysis":

    st.title("SignalAlpha — Multi-Stock Frequency Intelligence")
    st.sidebar.header("Controls")

    STOCK_LIST = [
        "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
        "ICICIBANK.NS", "SBIN.NS", "AAPL", "MSFT", "GOOGL", "AMZN"
    ]

    tickers = st.sidebar.multiselect("Select Stocks", STOCK_LIST, default=["RELIANCE.NS"])
    cutoff  = st.sidebar.slider("Frequency Cutoff", 0.01, 0.5, 0.1)

    if not tickers:
        st.warning("Please select at least one stock from the sidebar.")
        st.stop()

    # Fetch data
    data_dict = {}
    with st.spinner("Fetching market data..."):
        time.sleep(1)
        for ticker in tickers:
            df = yf.download(ticker, period="2y", interval="1d", auto_adjust=True)
            data_dict[ticker] = df

    # Price Chart + FFT Spectrum
    col1, col2 = st.columns(2)

    with col1:
        fig_price = go.Figure()
        for ticker in tickers:
            prices = data_dict[ticker]['Close'].squeeze().dropna().astype(np.float64)
            fig_price.add_trace(go.Scatter(x=prices.index, y=prices.values, name=ticker))
        fig_price.update_layout(
            title="Stock Prices", template="plotly_dark",
            xaxis_title="Date", yaxis_title="Price"
        )
        st.plotly_chart(fig_price, use_container_width=True)

    with col2:
        fig_fft = go.Figure()
        cycle_summary = {}

        for ticker in tickers:
            prices = data_dict[ticker]['Close'].squeeze().dropna().astype(np.float64)
            if len(prices) < 10:
                continue
            returns = compute_returns(prices)
            freqs, mags = fft_spectrum(returns)

            fig_fft.add_trace(go.Scatter(
                x=freqs, y=mags, name=f"{ticker} spectrum", opacity=0.25
            ))

            peak_idx = np.argsort(mags)[-5:]
            labels, cycles = [], []
            for i in peak_idx:
                f = float(freqs[i])
                if f > 0.001:
                    days = round(1.0 / f, 1)
                    labels.append(f"{days}d")
                    cycles.append(days)
                else:
                    labels.append("")

            if cycles:
                cycle_summary[ticker] = round(float(np.mean(cycles)), 1)

            fig_fft.add_trace(go.Scatter(
                x=freqs[peak_idx], y=mags[peak_idx],
                mode='markers+text',
                marker=dict(size=10, color='red'),
                text=labels, textposition="top center",
                textfont=dict(size=12, color="white"),
                name=f"{ticker} dominant"
            ))

        fig_fft.update_layout(
            title="Frequency Spectrum with Dominant Cycles", template="plotly_dark",
            xaxis_title="Frequency (Cycles per Day)", yaxis_title="Magnitude"
        )
        st.plotly_chart(fig_fft, use_container_width=True)

    # Filtered Signal + Trend
    st.subheader("Market Signal (Noise-Reduced + Trend)")
    fig_signal    = go.Figure()
    trend_summary = {}

    for ticker in tickers:
        prices = data_dict[ticker]['Close'].squeeze().dropna().astype(np.float64)
        if len(prices) < 10:
            continue
        returns = compute_returns(prices)
        sig, trend = filtered_trend(returns, cutoff)

        fig_signal.add_trace(go.Scatter(y=sig,   name=f"{ticker} Filtered", opacity=0.4))
        fig_signal.add_trace(go.Scatter(y=trend, name=f"{ticker} Trend", line=dict(width=3)))

        slope = float(trend[-1]) - float(trend[0])
        trend_summary[ticker] = "Uptrend" if slope > 0 else ("Downtrend" if slope < 0 else "Neutral")

    fig_signal.update_layout(
        template="plotly_dark",
        xaxis_title="Time (Data Points)", yaxis_title="Filtered Return Value"
    )
    st.plotly_chart(fig_signal, use_container_width=True)

    # Interpretation Summary
    st.markdown("---")
    st.subheader("Market Interpretation Summary")
    for ticker in tickers:
        st.markdown(f"### {ticker}")
        if ticker in cycle_summary:
            st.write(f"Dominant Cycle ≈ {cycle_summary[ticker]} days")
        if ticker in trend_summary:
            st.write(f"Trend: {trend_summary[ticker]}")

    # Market Insight Panel
    st.markdown("---")
    st.subheader("Market Insight Panel")

    for ticker in tickers:
        prices = data_dict[ticker]['Close'].squeeze().dropna().astype(np.float64)
        if len(prices) < 10:
            st.markdown(f"### {ticker} — Insufficient data")
            continue
        returns = compute_returns(prices)
        noise_level, signal_level = noise_and_signal(returns)
        volatility = float(np.std(returns))

        st.markdown(f"### {ticker}")
        if noise_level > signal_level:
            st.warning("High noise → Market is unstable / unpredictable")
        else:
            st.success("Stronger structure → Some trend present")

        if volatility > 0.03:
            st.warning("High volatility → Risky movement")
        else:
            st.info("Moderate volatility")

        if noise_level > signal_level and volatility > 0.03:
            st.error("Avoid trading — market too noisy")
        elif signal_level > noise_level and volatility < 0.02:
            st.success("Stable conditions — trend-following may work")
        else:
            st.info("Mixed signals — proceed with caution")

    st.markdown("---")
    st.markdown("Built with Signal Processing + Finance | Multi-Stock Analysis")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 2 — War Impact Analyzer (UNIQUE BEHAVIOR FOR EACH ASSET)
# ════════════════════════════════════════════════════════════════════════════════

else:
    st.title("⚔️ War Impact Analyzer")
    st.markdown(
        "Simulated market data showing how geopolitical conflict events disrupt market "
        "frequency patterns. **Each asset has unique behavior** matching real-world characteristics."
    )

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
    st.sidebar.header("War Impact Controls")
    selected_asset = st.sidebar.selectbox("Select Asset", list(ASSET_PROFILES.keys()))
    selected_event = st.sidebar.selectbox("Select War Event", list(WAR_EVENTS.keys()))
    war_cutoff     = st.sidebar.slider("FFT Frequency Cutoff", 0.01, 0.5, 0.1, key="war_cutoff")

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

    # ── Event Banner with Asset Description ───────────────────────────────────────────
    st.markdown(f"""
    <div style="background:#1e2a3a;border-left:4px solid {profile['color']};padding:12px 18px;
                border-radius:6px;margin-bottom:16px;">
      <strong style="color:{profile['color']};">📅 {selected_event} — {selected_asset}</strong><br>
      <span style="color:#cbd5e1;font-size:0.9rem;">{event_info['desc']}</span><br>
      <span style="color:#94a3b8;font-size:0.85rem;">📈 {profile['desc']}</span>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "ℹ️ Prices are synthetically generated with **asset-specific behavior**. "
        "Oil spikes violently, gold gradually rises, defence stocks step up, indices dip then recover."
    )

    # ── 3×2 Plot Grid ─────────────────────────────────────────────────────────
    st.subheader(f"📊 {selected_asset} — Signal Analysis")

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            "Full Price Chart (war date = red line)",
            "Daily Log Returns (war date = red line)",
            f"FFT Spectrum — BEFORE War (dominant cycle ≈ {cycle_b} days)" if cycle_b else "FFT Spectrum — BEFORE War",
            f"FFT Spectrum — AFTER War (dominant cycle ≈ {cycle_a} days)" if cycle_a else "FFT Spectrum — AFTER War",
            "Filtered Trend — BEFORE War",
            "Filtered Trend — AFTER War",
        ),
        vertical_spacing=0.10,
        horizontal_spacing=0.08,
    )

    asset_color = profile["color"]
    war_x_str   = event_info["date"]

    # Plot 1 — Full price chart
    fig.add_trace(go.Scatter(
        x=prices_all.index, y=prices_all.values,
        name="Price", line=dict(color=asset_color, width=1.5)
    ), row=1, col=1)

    # Plot 2 — Full log returns
    ret_all   = compute_returns(prices_all)
    dates_ret = prices_all.index[1: 1 + len(ret_all)]
    fig.add_trace(go.Scatter(
        x=dates_ret, y=ret_all,
        name="Returns", line=dict(color="#fbbf24", width=1), opacity=0.85
    ), row=1, col=2)

    # Red vertical war-date lines
    for xref in ("x1", "x2"):
        fig.add_shape(
            type="line",
            x0=war_x_str, x1=war_x_str,
            y0=0, y1=1,
            xref=xref, yref="paper",
            line=dict(color="red", width=2, dash="dash"),
        )

    # War date annotation above price chart
    fig.add_annotation(
        x=war_x_str, y=1.03,
        xref="x1", yref="paper",
        text="⚔️ War Event",
        showarrow=False,
        font=dict(color="red", size=11),
    )

    # Plot 3 — FFT before (green)
    fig.add_trace(go.Scatter(
        x=fb_freqs, y=fb_mags,
        name="FFT Before", line=dict(color="#22c55e", width=2), opacity=0.9,
        fill="tozeroy", fillcolor="rgba(34,197,94,0.12)"
    ), row=2, col=1)

    # Plot 4 — FFT after (red)
    fig.add_trace(go.Scatter(
        x=fa_freqs, y=fa_mags,
        name="FFT After", line=dict(color="#ef4444", width=2), opacity=0.9,
        fill="tozeroy", fillcolor="rgba(239,68,68,0.12)"
    ), row=2, col=2)

    # Plot 5 — Filtered trend before
    fig.add_trace(go.Scatter(
        y=sig_b, name="Signal Before",
        line=dict(color="#22c55e", width=1), opacity=0.3
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        y=trend_b, name="Trend Before",
        line=dict(color="#4ade80", width=3)
    ), row=3, col=1)

    # Plot 6 — Filtered trend after
    fig.add_trace(go.Scatter(
        y=sig_a, name="Signal After",
        line=dict(color="#ef4444", width=1), opacity=0.3
    ), row=3, col=2)
    fig.add_trace(go.Scatter(
        y=trend_a, name="Trend After",
        line=dict(color="#f87171", width=3)
    ), row=3, col=2)

    fig.update_layout(
        height=950,
        template="plotly_dark",
        showlegend=False,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        margin=dict(t=60, b=40, l=40, r=40),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#1e293b")

    st.plotly_chart(fig, use_container_width=True)

    # ── Metrics Panel ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📐 Before vs After — Metrics Comparison")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Dominant Cycle (Before)", f"{cycle_b} days" if cycle_b else "N/A")
        st.metric("Dominant Cycle (After)",  f"{cycle_a} days" if cycle_a else "N/A")

    with c2:
        st.metric("Noise Level (Before)", f"{noise_b:.4f}")
        st.metric(
            "Noise Level (After)", f"{noise_a:.4f}",
            delta=f"{noise_change_pct:+.1f}%",
            delta_color="inverse"
        )

    with c3:
        st.metric("Trend Direction (Before)", dir_b)
        st.metric("Trend Direction (After)",  dir_a)

    with c4:
        vol_b  = float(np.std(ret_before)) * 100
        vol_a  = float(np.std(ret_after))  * 100
        vol_chg = vol_a - vol_b
        st.metric("Daily Volatility (Before)", f"{vol_b:.2f}%")
        st.metric(
            "Daily Volatility (After)", f"{vol_a:.2f}%",
            delta=f"{vol_chg:+.2f}%", delta_color="inverse"
        )

    # ── Automatic Conclusion ───────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🧠 Automatic Market Conclusion")

    if noise_change_pct > 20:
        st.error(
            f"🔴 **SEVERE DISRUPTION** — Noise increased by **{noise_change_pct:.1f}%** after the event.  \n"
            f"Dominant cycle shortened: {cycle_b} → {cycle_a} days (high-frequency chaos).  \n"
            f"**{selected_asset} reaction:** {profile['desc']}"
        )
    elif noise_change_pct > 0:
        st.warning(
            f"🟡 **MODERATE IMPACT** — Noise increased by **{noise_change_pct:.1f}%** after the event.  \n"
            f"Dominant cycle shifted: {cycle_b} → {cycle_a} days.  \n"
            f"**{selected_asset} reaction:** {profile['desc']}"
        )
    else:
        st.success(
            f"🟢 **STABLE** — Noise did not increase (Δ {noise_change_pct:.1f}%).  \n"
            f"Cycle: {cycle_b} → {cycle_a} days.  \n"
            f"**{selected_asset} reaction:** {profile['desc']}"
        )

    # ── FFT Overlay Comparison ─────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🔬 FFT Overlay — Before vs After")

    fig_ov = go.Figure()
    fig_ov.add_trace(go.Scatter(
        x=fb_freqs, y=fb_mags, name="Before War",
        line=dict(color="#22c55e", width=2), opacity=0.85,
        fill="tozeroy", fillcolor="rgba(34,197,94,0.10)"
    ))
    fig_ov.add_trace(go.Scatter(
        x=fa_freqs, y=fa_mags, name="After War",
        line=dict(color="#ef4444", width=2), opacity=0.85,
        fill="tozeroy", fillcolor="rgba(239,68,68,0.10)"
    ))
    fig_ov.update_layout(
        template="plotly_dark", height=340,
        xaxis_title="Frequency (Cycles per Day)",
        yaxis_title="Magnitude",
        legend=dict(orientation="h", y=1.05),
        paper_bgcolor="#0e1117",
        margin=dict(t=40, b=40, l=40, r=20)
    )
    st.plotly_chart(fig_ov, use_container_width=True)

    st.markdown("---")
    st.markdown(
        "⚠️ *All prices in this section are synthetic simulations with **asset-specific behavior**. "
        "Oil spikes violently, gold gradually rises, defence stocks step up, indices dip then recover. "
        "FFT analysis and structural conclusions are mathematically real.*"
    )
    st.markdown("Built with Signal Processing + Finance | War Impact Analyzer")