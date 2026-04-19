import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# ─── Configuración de la Página ───────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnSense | El Ojo del Dios Máquina",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS del Cuadragésimo Primer Milenio ──────────────────────────────────────
# Paleta gótica: negro profundo, dorado imperial, rojo herejía, pergamino antiguo
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700;900&family=Crimson+Text:ital,wght@0,400;0,600;1,400&display=swap');

    /* ── Base Imperial ── */
    html, body, [class*="css"] {
        font-family: 'Crimson Text', Georgia, serif;
        color: #c9b99a;
    }
    .main { background-color: #0a0a0f; }

    /* ── Sidebar del Escriba ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d0d14 0%, #12101a 100%);
        border-right: 2px solid #3a2a1a;
    }

    /* ── Tipografía Imperial ── */
    h1 {
        font-family: 'Cinzel', serif !important;
        font-weight: 900 !important;
        color: #d4a841 !important;
        text-shadow: 0 0 20px rgba(212,168,65,0.3);
        letter-spacing: 2px !important;
    }
    h2, h3 {
        font-family: 'Cinzel', serif !important;
        font-weight: 600 !important;
        color: #c9b99a !important;
        letter-spacing: 1px !important;
    }

    /* ── Separadores con ornamento ── */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #3a2a1a, #d4a841, #3a2a1a, transparent);
    }

    /* ── Tarjeta de Herejía (Riesgo Alto) ── */
    .risk-card-high {
        background: linear-gradient(135deg, #1a0a0a, #2a0f0f);
        border: 2px solid #8b0000;
        border-radius: 4px;
        padding: 32px;
        text-align: center;
        box-shadow: 0 0 25px rgba(139,0,0,0.4), inset 0 0 30px rgba(139,0,0,0.1);
        position: relative;
    }
    .risk-card-high::before {
        content: '☠';
        position: absolute;
        top: 8px;
        right: 14px;
        font-size: 1.4rem;
        opacity: 0.4;
    }

    /* ── Tarjeta de Lealtad (Riesgo Bajo) ── */
    .risk-card-low {
        background: linear-gradient(135deg, #0a1a0d, #0f2a14);
        border: 2px solid #2a6e3f;
        border-radius: 4px;
        padding: 32px;
        text-align: center;
        box-shadow: 0 0 25px rgba(42,110,63,0.3), inset 0 0 30px rgba(42,110,63,0.1);
        position: relative;
    }
    .risk-card-low::before {
        content: '⚜';
        position: absolute;
        top: 8px;
        right: 14px;
        font-size: 1.4rem;
        opacity: 0.4;
    }

    /* ── Textos de las tarjetas ── */
    .risk-label {
        font-family: 'Cinzel', serif;
        font-size: 2rem;
        font-weight: 900;
        margin-bottom: 6px;
        letter-spacing: 3px;
        text-transform: uppercase;
    }
    .risk-sublabel {
        font-family: 'Crimson Text', serif;
        font-size: 1.05rem;
        color: #888;
        font-style: italic;
    }

    /* ── Barra de Corrupción ── */
    .corruption-bar-bg {
        background: #1a1520;
        border-radius: 4px;
        height: 20px;
        margin-top: 14px;
        overflow: hidden;
        border: 1px solid #3a2a1a;
    }
    .corruption-bar-fill {
        height: 100%;
        border-radius: 3px;
        transition: width 0.8s ease;
    }
    .corruption-number {
        font-family: 'Cinzel', serif;
        font-size: 3.2rem;
        font-weight: 900;
        text-align: center;
        text-shadow: 0 0 15px currentColor;
    }

    /* ── Captions y pies de página ── */
    .imperial-footer {
        text-align: center;
        color: #5a4a3a;
        font-family: 'Crimson Text', serif;
        font-style: italic;
        font-size: 0.9rem;
        margin-top: 20px;
        padding-top: 10px;
        border-top: 1px solid #2a1a0a;
    }

    /* ── Header del Códice ── */
    .codex-header {
        text-align: center;
        padding: 10px 0;
        margin-bottom: 10px;
    }
    .codex-header .aquila {
        font-size: 2.5rem;
        color: #d4a841;
        text-shadow: 0 0 15px rgba(212,168,65,0.5);
    }
    .codex-subtitle {
        font-family: 'Crimson Text', serif;
        font-style: italic;
        color: #7a6a5a;
        font-size: 1rem;
    }

    /* ── Métricas con estilo imperial ── */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #12101a, #1a1520);
        border: 1px solid #3a2a1a;
        border-radius: 4px;
        padding: 12px;
    }
    [data-testid="stMetricLabel"] {
        font-family: 'Cinzel', serif !important;
        font-size: 0.75rem !important;
        color: #8a7a6a !important;
    }
    [data-testid="stMetricValue"] {
        font-family: 'Cinzel', serif !important;
        color: #d4a841 !important;
    }

    /* ── Selectbox y Sliders ── */
    .stSelectbox label, .stSlider label, .stNumberInput label {
        font-family: 'Cinzel', serif !important;
        color: #8a7a6a !important;
        font-size: 0.85rem !important;
    }
</style>
""", unsafe_allow_html=True)


# ─── Carga del Modelo ─────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model        = joblib.load('models/gb_model.pkl')
    scaler       = joblib.load('models/scaler.pkl')
    feature_cols = joblib.load('models/model_columns.pkl')
    return model, scaler, feature_cols

try:
    model, scaler, feature_cols = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


# ─── Aquila Imperial y Header ─────────────────────────────────────────────────
st.markdown("""
<div class="codex-header">
    <div class="aquila">🦅</div>
</div>
""", unsafe_allow_html=True)
st.markdown("# ⚙️ CHURNSENSE")
st.markdown("""
<div class="codex-header">
    <div class="codex-subtitle">"Cogitador del Adeptus Data · Espíritu de la Máquina v2.0 · Al servicio del Dios Máquina"</div>
</div>
""", unsafe_allow_html=True)
st.divider()

if not model_loaded:
    st.error("⚠️ El Espíritu de la Máquina no ha sido despertado. Ejecuta el rito de entrenamiento: `python churn_train.py`")
    st.stop()


# ─── Sidebar: Consola del Escriba ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📜 Escrutinio del Sujeto")
    st.caption("Introduce los registros del ciudadano para el escaneo de lealtad imperial.")
    st.divider()

    tenure          = st.slider("Ciclos de Servicio (Tenure)",       0, 72, 6)
    monthly_charges = st.slider("Diezmo Mensual (USD)",              18.0, 120.0, 70.0, step=0.5)
    total_charges   = st.number_input("Diezmo Total Acumulado (USD)", min_value=0.0, value=float(monthly_charges * tenure) or 1.0)
    senior          = st.selectbox("¿Adulto Mayor?",                  ["No", "Sí"])
    partner         = st.selectbox("¿Tiene Compañero?",               ["No", "Yes"])
    dependents      = st.selectbox("¿Tiene Dependientes?",            ["No", "Yes"])
    contract        = st.selectbox("Juramento de Servicio",           ["Month-to-month", "One year", "Two year"])
    internet        = st.selectbox("Red Astropática",                 ["Fiber optic", "DSL", "No"])
    paperless       = st.selectbox("Facturación Digital",             ["Yes", "No"])
    payment         = st.selectbox("Método de Tributo", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    phone_service   = st.selectbox("¿Enlace Vox activo?",            ["Yes", "No"])
    multiple_lines  = st.selectbox("¿Líneas Vox Múltiples?",         ["No", "Yes", "No phone service"])
    online_security = st.selectbox("Seguridad del Escudo Gellar",    ["No", "Yes", "No internet service"])
    online_backup   = st.selectbox("Respaldo del Archivista",        ["No", "Yes", "No internet service"])
    device_prot     = st.selectbox("Protección de Artefactos",       ["No", "Yes", "No internet service"])
    tech_support    = st.selectbox("Tecnosacerdotes (Soporte)",      ["No", "Yes", "No internet service"])
    streaming_tv    = st.selectbox("Propaganda Imperial (TV)",       ["No", "Yes", "No internet service"])
    streaming_mov   = st.selectbox("Propaganda Imperial (Filmes)",   ["No", "Yes", "No internet service"])
    gender          = st.selectbox("Género",                         ["Male", "Female"])

    st.divider()
    st.caption("⚙️ *Ave Imperator. Los datos son eternos.*")


# ─── Preprocesamiento de la entrada ───────────────────────────────────────────
def build_customer_df():
    data = {
        'tenure':          tenure,
        'MonthlyCharges':  monthly_charges,
        'TotalCharges':    total_charges,
        'SeniorCitizen':   1 if senior == "Sí" else 0,
        'gender':          gender,
        'Partner':         partner,
        'Dependents':      dependents,
        'PhoneService':    phone_service,
        'MultipleLines':   multiple_lines,
        'InternetService': internet,
        'OnlineSecurity':  online_security,
        'OnlineBackup':    online_backup,
        'DeviceProtection':device_prot,
        'TechSupport':     tech_support,
        'StreamingTV':     streaming_tv,
        'StreamingMovies': streaming_mov,
        'Contract':        contract,
        'PaperlessBilling':paperless,
        'PaymentMethod':   payment,
    }
    df = pd.DataFrame([data])
    cat_cols = df.select_dtypes(include=['object', 'string']).columns
    df_enc = pd.get_dummies(df, columns=cat_cols)

    # Alinear columnas al Espíritu de la Máquina entrenado
    df_aligned = pd.DataFrame(columns=feature_cols)
    df_aligned = pd.concat([df_aligned, df_enc], ignore_index=True)
    df_aligned = df_aligned.fillna(0)[feature_cols]
    return df_aligned


# ─── Predicción del Cogitador ─────────────────────────────────────────────────
df_input    = build_customer_df()
X_scaled    = scaler.transform(df_input)
prediction  = model.predict(X_scaled)[0]
probability = model.predict_proba(X_scaled)[0][1] * 100


# ─── Dashboard Principal: Veredicto y Nivel de Corrupción ─────────────────────
col_result, col_gauge = st.columns([1, 1], gap="large")

with col_result:
    st.markdown("### 🔱 Veredicto del Espíritu de la Máquina")
    if prediction == 1:
        st.markdown(f"""
        <div class="risk-card-high">
            <div class="risk-label" style="color:#cc3333">☠ HEREJÍA DETECTADA</div>
            <div class="risk-sublabel">El Cogitador ha identificado corrupción en el sujeto. Protocolo de retención recomendado.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="risk-card-low">
            <div class="risk-label" style="color:#3a9e5c">⚜ SIERVO LEAL</div>
            <div class="risk-sublabel">El escáner confirma lealtad estable. El ciudadano permanece bajo el estandarte.</div>
        </div>
        """, unsafe_allow_html=True)

with col_gauge:
    st.markdown("### 📊 Nivel de Corrupción")
    bar_color = "#cc3333" if probability >= 50 else "#3a9e5c"
    st.markdown(f"""
    <div style="margin-top:10px;">
        <div class="corruption-number" style="color:{bar_color};">
            {probability:.1f}%
        </div>
        <div class="corruption-bar-bg">
            <div class="corruption-bar-fill" style="width:{probability}%; background: linear-gradient(90deg, {bar_color}88, {bar_color});"></div>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#5a4a3a; margin-top:6px; font-family:'Cinzel',serif;">
            <span>LEALTAD</span><span>UMBRAL</span><span>HEREJÍA</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ─── Escrutinio de Inconsistencias ────────────────────────────────────────────
# Detectar datos corruptos que pueden degradar el juicio del Espíritu de la Máquina
warnings = []
if tenure > 0 and total_charges == 0:
    warnings.append("☠ El sujeto lleva **ciclos activo** pero su tributo total es **$0.00**. Datos sospechosos de corrupción.")
if tenure == 0 and total_charges > 0:
    warnings.append("☠ El sujeto es un **recluta nuevo** (0 ciclos) pero ya registra tributos pagados. Revisa el expediente.")
if internet == "No" and any(s == "Yes" for s in [online_security, online_backup, device_prot, tech_support, streaming_tv, streaming_mov]):
    warnings.append("☠ Se declaró **sin Red Astropática** pero posee servicios que la requieren. Los registros huelen a herejía técnica.")
if monthly_charges > 0 and tenure > 0 and total_charges < monthly_charges:
    warnings.append("☠ El **tributo total** es menor que un solo **diezmo mensual**. Inconsistencia detectada en los registros.")

if warnings:
    for w in warnings:
        st.warning(w)

# ─── Registro Imperial del Sujeto ────────────────────────────────────────────
st.markdown("### 📋 Registro Imperial del Sujeto")
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("⏳ Ciclos Activo",      f"{tenure} ciclos")
with m2:
    st.metric("💰 Diezmo Mensual",     f"${monthly_charges:.2f}")
with m3:
    st.metric("📜 Juramento",          contract)
with m4:
    st.metric("🌐 Red Astropática",    internet)

st.divider()

# ─── Reliquias del Escrutinio (Gráficos) ─────────────────────────────────────
has_fi  = os.path.exists("outputs/figures/feature_importance.png")
has_roc = os.path.exists("outputs/figures/curva_roc.png")

if has_fi or has_roc:
    st.markdown("### 🧠 Reliquias del Cogitador")

    if has_fi and has_roc:
        col_fi, col_roc = st.columns(2)
        with col_fi:
            st.caption("⚔️ Tentaciones Dominantes (Feature Importance)")
            st.image("outputs/figures/feature_importance.png", width='stretch')
        with col_roc:
            st.caption("🛡️ Sello de Pureza (Curva ROC)")
            st.image("outputs/figures/curva_roc.png", width='stretch')
    elif has_fi:
        st.image("outputs/figures/feature_importance.png", width='stretch')
    elif has_roc:
        st.image("outputs/figures/curva_roc.png", width='stretch')

# ─── Pie de Página Imperial ──────────────────────────────────────────────────
st.markdown("""
<div class="imperial-footer">
    ⚙️ ChurnSense v2.0 · Al servicio del Dios Máquina · Dataset: <a href="https://www.kaggle.com/datasets/dileep070/logisticregression-telecomcustomer-churmprediction" style="color:#d4a841;">Kaggle — Telecom Customer Churn</a> ⚙️
</div>
""", unsafe_allow_html=True)
