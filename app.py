"""
Nozzle Clogging Detection v2 - MSPC Enhanced Dashboard
=======================================================
Hotelling T² + SPE (Squared Prediction Error) 기반 다변량 통계적 공정 관리(MSPC)
FFT 신호처리 + ML 분류 + MSPC 이상탐지의 3-Layer 결합.

Tabs:
  1. FFT Comparison       - Normal vs Clogged 스펙트럼 비교
  2. Energy Distribution  - 대역 에너지 분포 + 임계값
  3. MSPC Control Charts  - Hotelling T² + SPE 관리도 (NEW)
  4. MSPC Contributions   - Feature별 기여도 분석 (NEW)
  5. Sample Classification- 개별 신호 판별 (3-Layer)
  6. ML Model Comparison  - 3모델 앙상블 성능 비교
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils.audio_generator import (
    generate_normal_signal, generate_clogged_signal,
    generate_sample_batch, generate_wav_bytes,
    SAMPLE_RATE, DETECTION_BAND,
)
from utils.fft_analyzer import compute_fft, compute_band_energy, smooth_spectrum
from utils.feature_extractor import (
    extract_features, FEATURE_NAMES, FEATURE_DESCRIPTIONS_KR,
)
from utils.ml_classifier import (
    generate_training_data, compare_models, NozzleClassifier,
)
from utils.mspc_monitor import MSPCMonitor

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Nozzle Clogging Detection v2 - MSPC",
    page_icon="🔬",
    layout="wide",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container {padding-top: 1rem;}
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #2d3748; border-radius: 12px;
        padding: 20px; text-align: center; margin: 4px 0;
    }
    .metric-card .value {font-size: 1.8rem; font-weight: 900; color: #60a5fa;}
    .metric-card .label {font-size: 0.8rem; color: #8892a4; text-transform: uppercase; letter-spacing: 1px;}
    .alarm-card {border-color: #ef4444 !important;}
    .alarm-card .value {color: #f87171 !important;}
    .safe-card .value {color: #34d399 !important;}
    .stTabs [data-baseweb="tab-list"] {gap: 4px;}
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px; font-weight: 700; font-size: 0.9rem;
        border-radius: 8px 8px 0 0;
    }
    div[data-testid="stMetric"] > div {background: #111827; border-radius: 10px; padding: 12px;}
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("## Nozzle Clogging Detection v2")
st.markdown("**MSPC (Hotelling T² + SPE)** enhanced FFT + ML pipeline")


# ══════════════════════════════════════════════════════════════════════════════
# CACHED DATA & MODELS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def get_batch_energies(n=60):
    return generate_sample_batch(n, n)


@st.cache_data
def get_training_data():
    return generate_training_data(n_normal=150, n_clogged=150)


@st.cache_resource
def get_ml_models():
    X, y = get_training_data()
    return compare_models(X, y)


@st.cache_resource
def get_mspc_monitor():
    X, y = get_training_data()
    X_normal = X[y == 0]
    monitor = MSPCMonitor(n_components=0.95, alpha=0.01)
    fit_info = monitor.fit(X_normal)
    return monitor, fit_info


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Settings")

    st.markdown("**Detection Band (Hz)**")
    band_low = st.slider("Low", 500, 4000, DETECTION_BAND[0], 100)
    band_high = st.slider("High", 1000, 10000, DETECTION_BAND[1], 100)

    normal_e, clogged_e = get_batch_energies(60)
    default_threshold = (np.mean(normal_e) + np.mean(clogged_e)) / 2
    threshold = st.slider(
        "Energy Threshold",
        float(np.min(clogged_e)) * 0.5,
        float(np.max(normal_e)) * 1.5,
        float(default_threshold),
        0.0001,
        format="%.4f",
    )

    smoothing = st.slider("FFT Smoothing", 1, 31, 7, 2)

    st.markdown("---")
    st.markdown("**MSPC Parameters**")
    mspc_alpha = st.select_slider(
        "Significance Level (alpha)",
        options=[0.001, 0.005, 0.01, 0.025, 0.05, 0.10],
        value=0.01,
    )

    st.markdown("---")
    st.markdown("##### v2 Enhancements")
    st.markdown("""
    - Hotelling T² control chart
    - SPE (Q-stat) control chart
    - Feature contribution analysis
    - 3-Layer detection fusion
    """)


# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "FFT Comparison",
    "Energy Distribution",
    "MSPC Control Charts",
    "MSPC Contributions",
    "Sample Classification",
    "ML Model Comparison",
])


# ── TAB 1: FFT Comparison ───────────────────────────────────────────────────
with tab1:
    st.markdown("### FFT Spectrum: Normal vs Clogged")

    sig_normal = generate_normal_signal(seed=42)
    sig_clogged = generate_clogged_signal(seed=42)
    f_n, m_n = compute_fft(sig_normal)
    f_c, m_c = compute_fft(sig_clogged)
    m_n_s = smooth_spectrum(m_n, smoothing)
    m_c_s = smooth_spectrum(m_c, smoothing)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=["Normal Dispensing", "Clogged Nozzle"],
                        vertical_spacing=0.08)

    # Normal
    fig.add_trace(go.Scatter(x=f_n, y=m_n_s, mode="lines",
                             line=dict(color="#60a5fa", width=1),
                             name="Normal"), row=1, col=1)
    mask_n = (f_n >= band_low) & (f_n <= band_high)
    fig.add_trace(go.Scatter(x=f_n[mask_n], y=m_n_s[mask_n], fill="tozeroy",
                             fillcolor="rgba(96,165,250,0.3)",
                             line=dict(color="#3b82f6", width=2),
                             name=f"Detection Band"), row=1, col=1)

    # Clogged
    fig.add_trace(go.Scatter(x=f_c, y=m_c_s, mode="lines",
                             line=dict(color="#f87171", width=1),
                             name="Clogged"), row=2, col=1)
    mask_c = (f_c >= band_low) & (f_c <= band_high)
    fig.add_trace(go.Scatter(x=f_c[mask_c], y=m_c_s[mask_c], fill="tozeroy",
                             fillcolor="rgba(248,113,113,0.3)",
                             line=dict(color="#ef4444", width=2),
                             name="Detection Band"), row=2, col=1)

    for row in [1, 2]:
        fig.add_vline(x=band_low, line=dict(color="gold", dash="dash", width=1), row=row, col=1)
        fig.add_vline(x=band_high, line=dict(color="gold", dash="dash", width=1), row=row, col=1)

    fig.update_layout(height=600, template="plotly_dark",
                      xaxis2_title="Frequency (Hz)", yaxis_title="dB", yaxis2_title="dB",
                      showlegend=False, margin=dict(t=40, b=40))
    fig.update_xaxes(range=[0, 8000])
    st.plotly_chart(fig, use_container_width=True)

    e_n = compute_band_energy(sig_normal, band=(band_low, band_high))
    e_c = compute_band_energy(sig_clogged, band=(band_low, band_high))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Normal Energy", f"{e_n:.4f}")
    c2.metric("Clogged Energy", f"{e_c:.4f}")
    c3.metric("Delta", f"{((e_n - e_c) / e_n * 100):.1f}%")
    c4.metric("Threshold", f"{threshold:.4f}")


# ── TAB 2: Energy Distribution ──────────────────────────────────────────────
with tab2:
    st.markdown("### Detection Band Energy Distribution")

    fig2 = go.Figure()
    fig2.add_trace(go.Histogram(x=normal_e, nbinsx=20, name="Normal",
                                marker_color="rgba(96,165,250,0.7)"))
    fig2.add_trace(go.Histogram(x=clogged_e, nbinsx=20, name="Clogged",
                                marker_color="rgba(248,113,113,0.7)"))
    fig2.add_vline(x=threshold, line=dict(color="gold", dash="dash", width=2),
                   annotation_text=f"Threshold: {threshold:.4f}")
    fig2.update_layout(barmode="overlay", template="plotly_dark", height=400,
                       xaxis_title="Band Energy", yaxis_title="Count",
                       margin=dict(t=20, b=40))
    st.plotly_chart(fig2, use_container_width=True)

    # Accuracy
    tp = int(np.sum(normal_e >= threshold))
    tn = int(np.sum(clogged_e < threshold))
    fp = int(np.sum(clogged_e >= threshold))
    fn = int(np.sum(normal_e < threshold))
    total = len(normal_e) + len(clogged_e)
    acc = (tp + tn) / total

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{acc:.1%}")
    c2.metric("True Positive", f"{tp}/{len(normal_e)}")
    c3.metric("True Negative", f"{tn}/{len(clogged_e)}")
    c4.metric("Errors", f"{fp + fn}")

    # Box plot
    fig_box = go.Figure()
    fig_box.add_trace(go.Box(y=normal_e, name="Normal", marker_color="#60a5fa"))
    fig_box.add_trace(go.Box(y=clogged_e, name="Clogged", marker_color="#f87171"))
    fig_box.add_hline(y=threshold, line=dict(color="gold", dash="dash", width=2))
    fig_box.update_layout(template="plotly_dark", height=350, margin=dict(t=20, b=40),
                          yaxis_title="Band Energy")
    st.plotly_chart(fig_box, use_container_width=True)


# ── TAB 3: MSPC Control Charts ──────────────────────────────────────────────
with tab3:
    st.markdown("### MSPC Control Charts: Hotelling T² + SPE")
    st.markdown("""
    **Hotelling T²**: 정상 프로파일의 공분산 구조에서 벗어난 정도를 측정합니다.
    **SPE (Q-statistic)**: PCA 모델이 설명하지 못하는 잔차 변동을 측정합니다.
    관리한계선(UCL)을 초과하는 샘플은 이상(Anomaly)으로 판정됩니다.
    """)

    monitor, fit_info = get_mspc_monitor()
    X_all, y_all = get_training_data()

    # Refit with selected alpha if different
    if mspc_alpha != monitor.alpha:
        monitor_display = MSPCMonitor(n_components=0.95, alpha=mspc_alpha)
        X_normal = X_all[y_all == 0]
        fit_info = monitor_display.fit(X_normal)
    else:
        monitor_display = monitor

    result = monitor_display.classify(X_all)
    t2_vals = result["t2_values"]
    spe_vals = result["spe_values"]
    t2_lim = result["t2_limit"]
    spe_lim = result["spe_limit"]
    labels = y_all  # 0=normal, 1=clogged

    # Metrics row
    summary = monitor_display.get_summary(X_all, labels)
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("PCA Components", f"{fit_info['n_pca_components']}")
    mc2.metric("Variance Explained", f"{fit_info['variance_explained']:.1%}")
    mc3.metric("MSPC Accuracy", f"{summary['accuracy']:.1%}")
    mc4.metric("MSPC F1 Score", f"{summary['f1']:.3f}")

    # T² Control Chart
    st.markdown("#### Hotelling T² Control Chart")

    colors_t2 = np.where(labels == 0, "#60a5fa", "#f87171")
    symbols_t2 = np.where(labels == 0, "circle", "x")
    sample_idx = np.arange(len(t2_vals))

    fig_t2 = go.Figure()

    # Normal samples
    normal_mask = labels == 0
    clogged_mask = labels == 1
    fig_t2.add_trace(go.Scatter(
        x=sample_idx[normal_mask], y=t2_vals[normal_mask],
        mode="markers", name="Normal",
        marker=dict(color="#60a5fa", size=5, opacity=0.6),
    ))
    fig_t2.add_trace(go.Scatter(
        x=sample_idx[clogged_mask], y=t2_vals[clogged_mask],
        mode="markers", name="Clogged",
        marker=dict(color="#f87171", size=6, symbol="x", opacity=0.8),
    ))

    fig_t2.add_hline(y=t2_lim, line=dict(color="#fbbf24", dash="dash", width=2),
                     annotation_text=f"UCL (alpha={mspc_alpha}): {t2_lim:.2f}",
                     annotation_position="top right",
                     annotation_font=dict(color="#fbbf24", size=12))

    fig_t2.update_layout(template="plotly_dark", height=380,
                         xaxis_title="Sample Index", yaxis_title="Hotelling T²",
                         margin=dict(t=20, b=40),
                         legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig_t2, use_container_width=True)

    # SPE Control Chart
    st.markdown("#### SPE (Q-Statistic) Control Chart")

    fig_spe = go.Figure()
    fig_spe.add_trace(go.Scatter(
        x=sample_idx[normal_mask], y=spe_vals[normal_mask],
        mode="markers", name="Normal",
        marker=dict(color="#60a5fa", size=5, opacity=0.6),
    ))
    fig_spe.add_trace(go.Scatter(
        x=sample_idx[clogged_mask], y=spe_vals[clogged_mask],
        mode="markers", name="Clogged",
        marker=dict(color="#f87171", size=6, symbol="x", opacity=0.8),
    ))

    fig_spe.add_hline(y=spe_lim, line=dict(color="#fbbf24", dash="dash", width=2),
                      annotation_text=f"UCL (alpha={mspc_alpha}): {spe_lim:.2f}",
                      annotation_position="top right",
                      annotation_font=dict(color="#fbbf24", size=12))

    fig_spe.update_layout(template="plotly_dark", height=380,
                          xaxis_title="Sample Index", yaxis_title="SPE (Q-stat)",
                          margin=dict(t=20, b=40),
                          legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig_spe, use_container_width=True)

    # T² vs SPE scatter
    st.markdown("#### T² vs SPE Phase Diagram")

    fig_phase = go.Figure()
    fig_phase.add_trace(go.Scatter(
        x=t2_vals[normal_mask], y=spe_vals[normal_mask],
        mode="markers", name="Normal",
        marker=dict(color="#60a5fa", size=6, opacity=0.5),
    ))
    fig_phase.add_trace(go.Scatter(
        x=t2_vals[clogged_mask], y=spe_vals[clogged_mask],
        mode="markers", name="Clogged",
        marker=dict(color="#f87171", size=7, symbol="x", opacity=0.7),
    ))
    fig_phase.add_vline(x=t2_lim, line=dict(color="#fbbf24", dash="dash", width=1.5))
    fig_phase.add_hline(y=spe_lim, line=dict(color="#fbbf24", dash="dash", width=1.5))

    # Quadrant annotations
    fig_phase.add_annotation(x=t2_lim * 0.3, y=spe_lim * 0.3,
                             text="Normal", showarrow=False,
                             font=dict(color="#34d399", size=14, family="Arial Black"))
    fig_phase.add_annotation(x=t2_lim * 2.5, y=spe_lim * 2.5,
                             text="Anomaly", showarrow=False,
                             font=dict(color="#f87171", size=14, family="Arial Black"))

    fig_phase.update_layout(template="plotly_dark", height=450,
                            xaxis_title="Hotelling T²", yaxis_title="SPE",
                            margin=dict(t=20, b=40))
    st.plotly_chart(fig_phase, use_container_width=True)

    # Detection stats table
    st.markdown("#### Detection Statistics")
    stat_col1, stat_col2 = st.columns(2)
    with stat_col1:
        st.markdown("**Confusion Matrix (MSPC)**")
        st.markdown(f"""
        |  | Predicted Normal | Predicted Anomaly |
        |---|---|---|
        | **Actual Normal** | TN = {summary['tn']} | FP = {summary['fp']} |
        | **Actual Clogged** | FN = {summary['fn']} | TP = {summary['tp']} |
        """)

    with stat_col2:
        st.markdown("**Performance Metrics**")
        st.markdown(f"""
        | Metric | Value |
        |---|---|
        | Accuracy | {summary['accuracy']:.4f} |
        | Precision | {summary['precision']:.4f} |
        | Recall | {summary['recall']:.4f} |
        | F1 Score | {summary['f1']:.4f} |
        | T² Alarm Rate | {summary['t2_alarm_rate']:.1%} |
        | SPE Alarm Rate | {summary['spe_alarm_rate']:.1%} |
        """)


# ── TAB 4: MSPC Contributions ───────────────────────────────────────────────
with tab4:
    st.markdown("### MSPC Feature Contribution Analysis")
    st.markdown("""
    이상 판정된 샘플에서 **어떤 feature가 T²와 SPE 초과에 기여**했는지 분해합니다.
    이를 통해 이상의 **근본 원인(Root Cause)**을 식별할 수 있습니다.
    """)

    monitor_c, _ = get_mspc_monitor()
    X_all_c, y_all_c = get_training_data()

    # Pick representative samples
    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        normal_idx = st.selectbox(
            "Normal Sample Index",
            options=list(range(int(np.sum(y_all_c == 0)))),
            index=0,
        )
    with col_sel2:
        clogged_indices = np.where(y_all_c == 1)[0]
        clogged_sel = st.selectbox(
            "Clogged Sample Index",
            options=list(range(len(clogged_indices))),
            index=0,
        )

    x_normal_sample = X_all_c[y_all_c == 0][normal_idx]
    x_clogged_sample = X_all_c[clogged_indices[clogged_sel]]

    # T² Contributions comparison
    st.markdown("#### T² Feature Contributions")

    t2_contrib_n = monitor_c.compute_t2_contributions(x_normal_sample)
    t2_contrib_c = monitor_c.compute_t2_contributions(x_clogged_sample)

    fig_t2c = make_subplots(rows=1, cols=2, shared_yaxes=True,
                            subplot_titles=["Normal Sample", "Clogged Sample"],
                            horizontal_spacing=0.05)

    short_names = [n[:12] for n in FEATURE_NAMES]
    fig_t2c.add_trace(go.Bar(
        y=short_names, x=t2_contrib_n, orientation="h",
        marker_color="#60a5fa", name="Normal",
    ), row=1, col=1)
    fig_t2c.add_trace(go.Bar(
        y=short_names, x=t2_contrib_c, orientation="h",
        marker_color="#f87171", name="Clogged",
    ), row=1, col=2)

    fig_t2c.update_layout(template="plotly_dark", height=500,
                          showlegend=False, margin=dict(t=40, b=20, l=120))
    fig_t2c.update_xaxes(title_text="T² Contribution", row=1, col=1)
    fig_t2c.update_xaxes(title_text="T² Contribution", row=1, col=2)
    st.plotly_chart(fig_t2c, use_container_width=True)

    # SPE Contributions comparison
    st.markdown("#### SPE Feature Contributions")

    spe_contrib_n = monitor_c.compute_spe_contributions(x_normal_sample)
    spe_contrib_c = monitor_c.compute_spe_contributions(x_clogged_sample)

    fig_spec = make_subplots(rows=1, cols=2, shared_yaxes=True,
                             subplot_titles=["Normal Sample", "Clogged Sample"],
                             horizontal_spacing=0.05)

    fig_spec.add_trace(go.Bar(
        y=short_names, x=spe_contrib_n, orientation="h",
        marker_color="#60a5fa", name="Normal",
    ), row=1, col=1)
    fig_spec.add_trace(go.Bar(
        y=short_names, x=spe_contrib_c, orientation="h",
        marker_color="#f87171", name="Clogged",
    ), row=1, col=2)

    fig_spec.update_layout(template="plotly_dark", height=500,
                           showlegend=False, margin=dict(t=40, b=20, l=120))
    fig_spec.update_xaxes(title_text="SPE Contribution", row=1, col=1)
    fig_spec.update_xaxes(title_text="SPE Contribution", row=1, col=2)
    st.plotly_chart(fig_spec, use_container_width=True)

    # Top contributors table
    st.markdown("#### Top Anomaly Contributors (Clogged Sample)")
    t2_top = np.argsort(t2_contrib_c)[::-1][:5]
    spe_top = np.argsort(spe_contrib_c)[::-1][:5]

    tc1, tc2 = st.columns(2)
    with tc1:
        st.markdown("**T² Top 5 Contributors**")
        rows = []
        for i in t2_top:
            rows.append(f"| {FEATURE_NAMES[i]} | {FEATURE_DESCRIPTIONS_KR[FEATURE_NAMES[i]]} | {t2_contrib_c[i]:.4f} |")
        st.markdown("| Feature | Description | Contribution |\n|---|---|---|\n" + "\n".join(rows))

    with tc2:
        st.markdown("**SPE Top 5 Contributors**")
        rows = []
        for i in spe_top:
            rows.append(f"| {FEATURE_NAMES[i]} | {FEATURE_DESCRIPTIONS_KR[FEATURE_NAMES[i]]} | {spe_contrib_c[i]:.4f} |")
        st.markdown("| Feature | Description | Contribution |\n|---|---|---|\n" + "\n".join(rows))

    # PCA explained variance
    st.markdown("#### PCA Explained Variance")
    ev = monitor_c.pca.explained_variance_ratio_
    cum_ev = np.cumsum(ev)
    fig_pca = go.Figure()
    fig_pca.add_trace(go.Bar(x=list(range(1, len(ev) + 1)), y=ev,
                             name="Individual", marker_color="#60a5fa"))
    fig_pca.add_trace(go.Scatter(x=list(range(1, len(ev) + 1)), y=cum_ev,
                                 mode="lines+markers", name="Cumulative",
                                 line=dict(color="#fbbf24", width=2),
                                 marker=dict(size=6)))
    fig_pca.add_hline(y=0.95, line=dict(color="#34d399", dash="dot"),
                      annotation_text="95% threshold")
    fig_pca.update_layout(template="plotly_dark", height=300,
                          xaxis_title="Principal Component",
                          yaxis_title="Explained Variance Ratio",
                          margin=dict(t=20, b=40))
    st.plotly_chart(fig_pca, use_container_width=True)


# ── TAB 5: Sample Classification ────────────────────────────────────────────
with tab5:
    st.markdown("### 3-Layer Sample Classification")
    st.markdown("**Layer 1**: FFT Band Energy Threshold | **Layer 2**: ML Ensemble | **Layer 3**: MSPC (T² + SPE)")

    col_gen, col_upload = st.columns(2)

    with col_gen:
        st.markdown("**Generate Test Signal**")
        sig_type = st.radio("Signal Type", ["Normal", "Clogged", "Random"], horizontal=True)
        sig_seed = st.number_input("Seed", 0, 9999, 777)
        gen_btn = st.button("Generate & Classify")

    with col_upload:
        st.markdown("**Upload WAV File**")
        uploaded = st.file_uploader("Upload WAV", type=["wav"])

    sample_signal = None
    sample_actual = None
    sample_sr = SAMPLE_RATE

    if gen_btn:
        if sig_type == "Normal":
            sample_signal = generate_normal_signal(seed=sig_seed)
            sample_actual = "normal"
        elif sig_type == "Clogged":
            sample_signal = generate_clogged_signal(seed=sig_seed)
            sample_actual = "clogged"
        else:
            if sig_seed % 2 == 0:
                sample_signal = generate_normal_signal(seed=sig_seed)
                sample_actual = "normal"
            else:
                sample_signal = generate_clogged_signal(seed=sig_seed)
                sample_actual = "clogged"

    if uploaded is not None:
        import wave, io
        try:
            buf = io.BytesIO(uploaded.read())
            with wave.open(buf, "rb") as wf:
                sample_sr = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
                dtype = np.int16 if wf.getsampwidth() == 2 else np.int32
                data = np.frombuffer(raw, dtype=dtype).astype(np.float64)
                if wf.getnchannels() > 1:
                    data = data[::wf.getnchannels()]
                sample_signal = data / (np.max(np.abs(data)) + 1e-10)
                sample_actual = None
        except Exception as e:
            st.error(f"WAV parse error: {e}")

    if sample_signal is not None:
        st.markdown("---")

        # Layer 1: Threshold
        energy = compute_band_energy(sample_signal, sample_sr, band=(band_low, band_high))
        l1_result = "Normal" if energy >= threshold else "Clogged"
        l1_color = "#34d399" if l1_result == "Normal" else "#f87171"

        # Layer 2: ML
        ml_models = get_ml_models()
        best_name = max(ml_models, key=lambda k: ml_models[k]["cv_mean"])
        best_result = ml_models[best_name]
        classifier = NozzleClassifier(best_result["model"], best_result["scaler"])
        ml_pred = classifier.predict(sample_signal, sample_sr)
        l2_result = ml_pred["label"]
        l2_conf = ml_pred["confidence"]
        l2_color = "#34d399" if ml_pred["prediction"] == "normal" else "#f87171"

        # Layer 3: MSPC
        monitor_s, _ = get_mspc_monitor()
        feats = extract_features(sample_signal, sample_sr).reshape(1, -1)
        mspc_result = monitor_s.classify(feats)
        t2_val = float(mspc_result["t2_values"][0])
        spe_val = float(mspc_result["spe_values"][0])
        t2_alarm = bool(mspc_result["t2_alarm"][0])
        spe_alarm = bool(mspc_result["spe_alarm"][0])
        l3_alarm = t2_alarm or spe_alarm
        l3_result = "Clogged" if l3_alarm else "Normal"
        l3_color = "#f87171" if l3_alarm else "#34d399"

        # Fusion: majority vote
        votes = [l1_result, l2_result, l3_result]
        clogged_votes = sum(1 for v in votes if v == "Clogged")
        final_result = "Clogged" if clogged_votes >= 2 else "Normal"
        final_color = "#f87171" if final_result == "Clogged" else "#34d399"

        # Display 3-Layer results
        st.markdown("#### Detection Results")
        lc1, lc2, lc3, lc4 = st.columns(4)

        with lc1:
            st.markdown(f"""<div class="metric-card {'alarm-card' if l1_result == 'Clogged' else 'safe-card'}">
                <div class="label">Layer 1: Threshold</div>
                <div class="value">{l1_result}</div>
                <div class="label">Energy: {energy:.4f}</div>
            </div>""", unsafe_allow_html=True)

        with lc2:
            st.markdown(f"""<div class="metric-card {'alarm-card' if l2_result == 'Clogged' else 'safe-card'}">
                <div class="label">Layer 2: ML ({best_name})</div>
                <div class="value">{l2_result}</div>
                <div class="label">Confidence: {l2_conf:.1%}</div>
            </div>""", unsafe_allow_html=True)

        with lc3:
            st.markdown(f"""<div class="metric-card {'alarm-card' if l3_result == 'Clogged' else 'safe-card'}">
                <div class="label">Layer 3: MSPC</div>
                <div class="value">{l3_result}</div>
                <div class="label">T²={'ALARM' if t2_alarm else 'OK'} / SPE={'ALARM' if spe_alarm else 'OK'}</div>
            </div>""", unsafe_allow_html=True)

        with lc4:
            st.markdown(f"""<div class="metric-card {'alarm-card' if final_result == 'Clogged' else 'safe-card'}" style="border-width:2px;">
                <div class="label">FINAL (Majority Vote)</div>
                <div class="value" style="font-size:2.2rem;">{final_result}</div>
                <div class="label">{clogged_votes}/3 layers</div>
            </div>""", unsafe_allow_html=True)

        if sample_actual:
            correct = final_result.lower() == sample_actual
            st.markdown(
                f"**Ground Truth**: {sample_actual.upper()} | "
                f"**Prediction**: {final_result} | "
                f"{'Correct' if correct else 'Incorrect'}"
            )

        # ── ML 3-Model Ensemble Vote Detail ─────────────────────────
        st.markdown("#### ML Ensemble: Per-Model Votes")
        feats_flat = feats.flatten()
        vote_cols = st.columns(3)
        model_votes = {}
        for idx, (m_name, m_res) in enumerate(ml_models.items()):
            clf = NozzleClassifier(m_res["model"], m_res["scaler"])
            pred = clf.predict(sample_signal, sample_sr)
            model_votes[m_name] = pred
            is_clogged = pred["prediction"] == "clogged"
            with vote_cols[idx]:
                st.markdown(f"""<div class="metric-card {'alarm-card' if is_clogged else 'safe-card'}">
                    <div class="label">{m_name}</div>
                    <div class="value">{pred['label']}</div>
                    <div class="label">Conf: {pred['confidence']:.1%}</div>
                    <div class="label" style="margin-top:4px;">
                        Normal {pred['prob_normal']:.1%} | Clogged {pred['prob_clogged']:.1%}
                    </div>
                </div>""", unsafe_allow_html=True)

        ml_clogged = sum(1 for v in model_votes.values() if v["prediction"] == "clogged")
        ml_consensus = "Clogged" if ml_clogged >= 2 else "Normal"
        st.markdown(
            f"**ML Ensemble Vote**: {ml_clogged}/3 models voted Clogged "
            f"-> Ensemble = **{ml_consensus}**"
        )

        # ── Feature Values Table ─────────────────────────────────────
        st.markdown("#### Input Feature Values (16-dim)")
        feat_table_data = []
        for i, fname in enumerate(FEATURE_NAMES):
            feat_table_data.append({
                "#": i + 1,
                "Feature": fname,
                "Description": FEATURE_DESCRIPTIONS_KR.get(fname, ""),
                "Value": f"{feats_flat[i]:.6f}",
        })
        st.dataframe(feat_table_data, use_container_width=True, hide_index=True)

        # Feature radar chart: Normal avg vs Clogged avg vs This sample
        st.markdown("#### Feature Profile Comparison")
        X_all_feat, y_all_feat = get_training_data()
        normal_avg = np.mean(X_all_feat[y_all_feat == 0], axis=0)
        clogged_avg = np.mean(X_all_feat[y_all_feat == 1], axis=0)

        # Normalize all to 0-1 for radar comparability
        all_vals = np.vstack([normal_avg, clogged_avg, feats_flat])
        mins = all_vals.min(axis=0)
        maxs = all_vals.max(axis=0)
        rng = maxs - mins
        rng[rng < 1e-10] = 1
        norm_n = (normal_avg - mins) / rng
        norm_c = (clogged_avg - mins) / rng
        norm_s = (feats_flat - mins) / rng

        radar_names = [n[:10] for n in FEATURE_NAMES]
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=np.append(norm_n, norm_n[0]),
            theta=radar_names + [radar_names[0]],
            name="Normal Avg", line=dict(color="#60a5fa", width=2),
            fill="toself", fillcolor="rgba(96,165,250,0.08)",
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=np.append(norm_c, norm_c[0]),
            theta=radar_names + [radar_names[0]],
            name="Clogged Avg", line=dict(color="#f87171", width=2),
            fill="toself", fillcolor="rgba(248,113,113,0.08)",
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=np.append(norm_s, norm_s[0]),
            theta=radar_names + [radar_names[0]],
            name="This Sample", line=dict(color="#fbbf24", width=3),
        ))
        fig_radar.update_layout(
            template="plotly_dark", height=450,
            polar=dict(radialaxis=dict(range=[0, 1.05], showticklabels=False)),
            margin=dict(t=30, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # MSPC detail gauges
        st.markdown("#### MSPC Statistics")
        gc1, gc2 = st.columns(2)

        with gc1:
            fig_g1 = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=t2_val,
                delta={"reference": monitor_s.t2_limit, "relative": True,
                       "increasing": {"color": "#f87171"}, "decreasing": {"color": "#34d399"}},
                title={"text": "Hotelling T²"},
                gauge={
                    "axis": {"range": [0, max(t2_val * 1.5, monitor_s.t2_limit * 2)]},
                    "bar": {"color": "#f87171" if t2_alarm else "#60a5fa"},
                    "threshold": {
                        "line": {"color": "#fbbf24", "width": 3},
                        "thickness": 0.8,
                        "value": monitor_s.t2_limit,
                    },
                    "steps": [
                        {"range": [0, monitor_s.t2_limit], "color": "rgba(52,211,153,0.15)"},
                        {"range": [monitor_s.t2_limit, max(t2_val * 1.5, monitor_s.t2_limit * 2)],
                         "color": "rgba(248,113,113,0.15)"},
                    ],
                },
            ))
            fig_g1.update_layout(template="plotly_dark", height=250, margin=dict(t=60, b=20))
            st.plotly_chart(fig_g1, use_container_width=True)

        with gc2:
            fig_g2 = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=spe_val,
                delta={"reference": monitor_s.spe_limit, "relative": True,
                       "increasing": {"color": "#f87171"}, "decreasing": {"color": "#34d399"}},
                title={"text": "SPE (Q-stat)"},
                gauge={
                    "axis": {"range": [0, max(spe_val * 1.5, monitor_s.spe_limit * 2)]},
                    "bar": {"color": "#f87171" if spe_alarm else "#60a5fa"},
                    "threshold": {
                        "line": {"color": "#fbbf24", "width": 3},
                        "thickness": 0.8,
                        "value": monitor_s.spe_limit,
                    },
                    "steps": [
                        {"range": [0, monitor_s.spe_limit], "color": "rgba(52,211,153,0.15)"},
                        {"range": [monitor_s.spe_limit, max(spe_val * 1.5, monitor_s.spe_limit * 2)],
                         "color": "rgba(248,113,113,0.15)"},
                    ],
                },
            ))
            fig_g2.update_layout(template="plotly_dark", height=250, margin=dict(t=60, b=20))
            st.plotly_chart(fig_g2, use_container_width=True)

        # FFT spectrum of sample
        st.markdown("#### Sample FFT Spectrum")
        f_s, m_s = compute_fft(sample_signal, sample_sr)
        m_s_smooth = smooth_spectrum(m_s, smoothing)
        color = "#60a5fa" if final_result == "Normal" else "#f87171"

        fig_fft_s = go.Figure()
        fig_fft_s.add_trace(go.Scatter(x=f_s, y=m_s_smooth, mode="lines",
                                       line=dict(color=color, width=1.2), name="Spectrum"))
        mask_s = (f_s >= band_low) & (f_s <= band_high)
        fig_fft_s.add_trace(go.Scatter(x=f_s[mask_s], y=m_s_smooth[mask_s], fill="tozeroy",
                                       fillcolor=f"rgba({248 if final_result == 'Clogged' else 96},{113 if final_result == 'Clogged' else 165},{113 if final_result == 'Clogged' else 250},0.3)",
                                       line=dict(color=color, width=2), name="Detection Band"))
        fig_fft_s.add_vline(x=band_low, line=dict(color="gold", dash="dash", width=1))
        fig_fft_s.add_vline(x=band_high, line=dict(color="gold", dash="dash", width=1))
        fig_fft_s.update_layout(template="plotly_dark", height=350,
                                xaxis_title="Frequency (Hz)", yaxis_title="dB",
                                xaxis_range=[0, 8000], margin=dict(t=20, b=40))
        st.plotly_chart(fig_fft_s, use_container_width=True)

        # Contribution analysis for this sample
        if l3_alarm:
            st.markdown("#### MSPC Contribution Analysis (This Sample)")
            feats_flat = feats.flatten()
            t2c = monitor_s.compute_t2_contributions(feats_flat)
            spec = monitor_s.compute_spe_contributions(feats_flat)

            fig_contrib = make_subplots(rows=1, cols=2,
                                       subplot_titles=["T² Contributions", "SPE Contributions"],
                                       horizontal_spacing=0.08)
            fig_contrib.add_trace(go.Bar(
                y=short_names, x=t2c, orientation="h",
                marker_color=np.where(t2c > np.mean(t2c) * 2, "#f87171", "#60a5fa"),
            ), row=1, col=1)
            fig_contrib.add_trace(go.Bar(
                y=short_names, x=spec, orientation="h",
                marker_color=np.where(spec > np.mean(spec) * 2, "#f87171", "#60a5fa"),
            ), row=1, col=2)
            fig_contrib.update_layout(template="plotly_dark", height=450,
                                      showlegend=False, margin=dict(t=40, b=20, l=120))
            st.plotly_chart(fig_contrib, use_container_width=True)

        # Download WAV
        wav_buf = generate_wav_bytes(sample_signal, sample_sr)
        st.download_button("Download Sample as WAV", wav_buf,
                           file_name="sample.wav", mime="audio/wav")


# ── TAB 6: ML Model Comparison ──────────────────────────────────────────────
with tab6:
    st.markdown("### ML Model Performance Comparison")

    ml_results = get_ml_models()

    # Feature list
    with st.expander("16 Features Used"):
        for i, name in enumerate(FEATURE_NAMES):
            desc = FEATURE_DESCRIPTIONS_KR.get(name, "")
            st.markdown(f"**{i+1}.** `{name}` - {desc}")

    # Model comparison table
    st.markdown("#### 5-Fold Cross-Validation Results")

    table_rows = []
    best_cv = 0
    best_model = ""
    for name, res in ml_results.items():
        cv = res["cv_mean"]
        report = res["report"]
        table_rows.append({
            "Model": name,
            "CV Accuracy": f"{cv:.4f} (+/- {res['cv_std']:.4f})",
            "Precision": f"{report['weighted avg']['precision']:.4f}",
            "Recall": f"{report['weighted avg']['recall']:.4f}",
            "F1": f"{report['weighted avg']['f1-score']:.4f}",
        })
        if cv > best_cv:
            best_cv = cv
            best_model = name

    st.table(table_rows)
    st.success(f"Best Model: **{best_model}** (CV Accuracy: {best_cv:.4f})")

    # Confusion matrices
    st.markdown("#### Confusion Matrices")
    cm_cols = st.columns(len(ml_results))
    for col, (name, res) in zip(cm_cols, ml_results.items()):
        with col:
            cm = res["confusion_matrix"]
            fig_cm = go.Figure(go.Heatmap(
                z=cm, x=["Normal", "Clogged"], y=["Normal", "Clogged"],
                texttemplate="%{z}", colorscale="Blues",
                showscale=False,
            ))
            fig_cm.update_layout(
                title=dict(text=name, font=dict(size=13)),
                template="plotly_dark", height=280,
                xaxis_title="Predicted", yaxis_title="Actual",
                margin=dict(t=40, b=40, l=40, r=20),
            )
            st.plotly_chart(fig_cm, use_container_width=True)

    # Feature importance
    st.markdown("#### Feature Importance")
    fi_cols = st.columns(2)
    for idx, (name, res) in enumerate(ml_results.items()):
        imp = res.get("feature_importance")
        if imp is not None:
            with fi_cols[idx % 2]:
                sorted_idx = np.argsort(imp)
                fig_fi = go.Figure(go.Bar(
                    y=[FEATURE_NAMES[i][:15] for i in sorted_idx],
                    x=imp[sorted_idx],
                    orientation="h",
                    marker_color="#60a5fa",
                ))
                fig_fi.update_layout(
                    title=dict(text=name, font=dict(size=13)),
                    template="plotly_dark", height=420,
                    margin=dict(t=40, b=20, l=120, r=20),
                    xaxis_title="Importance",
                )
                st.plotly_chart(fig_fi, use_container_width=True)

    # MSPC vs ML comparison
    st.markdown("#### Method Comparison: Threshold vs ML vs MSPC")

    monitor_comp, _ = get_mspc_monitor()
    X_comp, y_comp = get_training_data()
    mspc_summary = monitor_comp.get_summary(X_comp, y_comp)

    # Threshold accuracy (on training data)
    n_e, c_e = get_batch_energies(60)
    th_tp = int(np.sum(n_e >= threshold))
    th_tn = int(np.sum(c_e < threshold))
    th_acc = (th_tp + th_tn) / (len(n_e) + len(c_e))

    comparison = [
        {"Method": "Threshold (Band Energy)", "Accuracy": f"{th_acc:.4f}",
         "Approach": "1D energy threshold", "Features": "1"},
        {"Method": f"ML ({best_model})", "Accuracy": f"{best_cv:.4f}",
         "Approach": "Supervised classification", "Features": "16"},
        {"Method": "MSPC (T² + SPE)", "Accuracy": f"{mspc_summary['accuracy']:.4f}",
         "Approach": "Multivariate statistical monitoring", "Features": "16 (PCA)"},
        {"Method": "3-Layer Fusion", "Accuracy": "See live test",
         "Approach": "Majority vote ensemble", "Features": "All"},
    ]
    st.table(comparison)

    st.markdown("""
    **Key Insight**: MSPC provides an **unsupervised** anomaly detection layer that doesn't require
    labeled clogged samples for training - it only needs normal operating data. This makes it
    especially valuable for **new equipment deployment** where failure examples are scarce.
    """)
