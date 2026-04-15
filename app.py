import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ─── Configuración de la Página ───────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnSense | Predicción de Abandono",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS Personalizado ────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background-color: #0f1117; }

    .risk-card-high {
        background: linear-gradient(135deg, #ff4b4b22, #ff4b4b11);
        border: 1px solid #ff4b4b;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
    }
    .risk-card-low {
        background: linear-gradient(135deg, #21c96422, #21c96411);
        border: 1px solid #21c964;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
    }
    .risk-label { font-size: 2.4rem; font-weight: 700; margin-bottom: 4px; }
    .risk-sublabel { font-size: 1rem; color: #888; }
    .metric-box {
        background: #1e2130;
        border-radius: 12px;
        padding: 12px 18px;
        text-align: center;
    }
    h1, h2, h3 { letter-spacing: -0.3px; }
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


# ─── Titulo y Header ──────────────────────────────────────────────────────────
st.markdown("# 📡 ChurnSense")
st.markdown("**Motor de Predicción de Abandono de Clientes** · Gradient Boosting + SMOTE")
st.divider()

if not model_loaded:
    st.error("⚠️ Los archivos del modelo no fueron encontrados. Por favor, ejecuta `churn_train.py` primero.")
    st.stop()


# ─── Sidebar: Parámetros del Cliente ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧑‍💼 Perfil del Cliente")
    st.caption("Ingresa los datos del cliente a evaluar.")
    st.divider()

    tenure          = st.slider("Meses como cliente (tenure)",     0, 72, 6)
    monthly_charges = st.slider("Cargo mensual (USD)",             18.0, 120.0, 70.0, step=0.5)
    total_charges   = st.number_input("Cargo total acumulado (USD)", min_value=0.0, value=float(monthly_charges * tenure) or 1.0)
    senior          = st.selectbox("¿Es adulto mayor?",             ["No", "Sí"])
    partner         = st.selectbox("¿Tiene pareja?",                ["No", "Yes"])
    dependents      = st.selectbox("¿Tiene dependientes?",          ["No", "Yes"])
    contract        = st.selectbox("Tipo de contrato",              ["Month-to-month", "One year", "Two year"])
    internet        = st.selectbox("Servicio de internet",          ["Fiber optic", "DSL", "No"])
    paperless       = st.selectbox("Facturación digital",           ["Yes", "No"])
    payment         = st.selectbox("Método de pago", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    phone_service   = st.selectbox("¿Tiene servicio telefónico?",   ["Yes", "No"])
    multiple_lines  = st.selectbox("¿Líneas múltiples?",            ["No", "Yes", "No phone service"])
    online_security = st.selectbox("Seguridad Online",              ["No", "Yes", "No internet service"])
    online_backup   = st.selectbox("Respaldo Online",               ["No", "Yes", "No internet service"])
    device_prot     = st.selectbox("Protección de Dispositivos",    ["No", "Yes", "No internet service"])
    tech_support    = st.selectbox("Soporte Técnico",               ["No", "Yes", "No internet service"])
    streaming_tv    = st.selectbox("Streaming TV",                  ["No", "Yes", "No internet service"])
    streaming_mov   = st.selectbox("Streaming Películas",           ["No", "Yes", "No internet service"])
    gender          = st.selectbox("Género",                        ["Male", "Female"])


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
    # En Pandas moderno, es mejor ser explícito con 'object' y 'string'
    cat_cols = df.select_dtypes(include=['object', 'string']).columns
    df_enc = pd.get_dummies(df, columns=cat_cols)

    # Alinear columnas al modelo entrenado
    df_aligned = pd.DataFrame(columns=feature_cols)
    df_aligned = pd.concat([df_aligned, df_enc], ignore_index=True)
    df_aligned = df_aligned.fillna(0)[feature_cols]
    return df_aligned


# ─── Predicción ───────────────────────────────────────────────────────────────
df_input    = build_customer_df()
X_scaled    = scaler.transform(df_input)
prediction  = model.predict(X_scaled)[0]
probability = model.predict_proba(X_scaled)[0][1] * 100


# ─── Dashboard Principal ───────────────────────────────────────────────────────
col_result, col_gauge = st.columns([1, 1], gap="large")

with col_result:
    st.markdown("### 🔎 Resultado de la Predicción")
    if prediction == 1:
        st.markdown(f"""
        <div class="risk-card-high">
            <div class="risk-label" style="color:#ff4b4b">⚠️ RIESGO DE ABANDONO</div>
            <div class="risk-sublabel">Este cliente presenta señales de fuga del servicio.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="risk-card-low">
            <div class="risk-label" style="color:#21c964">✅ CLIENTE RETENIDO</div>
            <div class="risk-sublabel">El cliente es estable según el modelo predictivo.</div>
        </div>
        """, unsafe_allow_html=True)

with col_gauge:
    st.markdown("### 📊 Probabilidad de Abandono")
    # Color dinámico de la barra
    bar_color = "#ff4b4b" if probability >= 50 else "#21c964"
    st.markdown(f"""
    <div style="margin-top:10px;">
        <div style="font-size:3rem; font-weight:700; color:{bar_color}; text-align:center;">
            {probability:.1f}%
        </div>
        <div style="background:#2a2d3a; border-radius:10px; height:18px; margin-top:14px; overflow:hidden;">
            <div style="width:{probability}%; height:100%; background:{bar_color}; border-radius:10px;
                        transition: width 0.5s ease;"></div>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#666; margin-top:4px;">
            <span>0%</span><span>50%</span><span>100%</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ─── Validación Inteligente de Datos ──────────────────────────────────────────
# Esto lo agregué para evitar predicciones sin sentido. En un producto real,
# si los datos del cliente no tienen lógica entre sí, la predicción tampoco
# la tendrá. No bloqueo el resultado, solo aviso — "defensive programming".
warnings = []
if tenure > 0 and total_charges == 0:
    warnings.append("⚠️ El cliente lleva **meses activo** pero sus cargos totales son **$0.00**. Esto podría generar una predicción poco confiable.")
if tenure == 0 and total_charges > 0:
    warnings.append("⚠️ El cliente es **nuevo** (0 meses) pero ya tiene cargos acumulados. Revisa los datos ingresados.")
if internet == "No" and any(s == "Yes" for s in [online_security, online_backup, device_prot, tech_support, streaming_tv, streaming_mov]):
    warnings.append("⚠️ Seleccionaste **sin servicio de internet** pero tiene servicios que lo requieren (seguridad, streaming, etc.). Revisa la coherencia de los datos.")
if monthly_charges > 0 and tenure > 0 and total_charges < monthly_charges:
    warnings.append("⚠️ El **cargo total** es menor que un solo **cargo mensual**. Normalmente debería ser mayor o igual.")

if warnings:
    for w in warnings:
        st.warning(w)

# ─── Resumen de Métricas del Perfil ──────────────────────────────────────────
st.markdown("### 📋 Resumen del Perfil Evaluado")
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("⏳ Meses activo",      f"{tenure} meses")
with m2:
    st.metric("💵 Cargo mensual",     f"${monthly_charges:.2f}")
with m3:
    st.metric("📄 Contrato",          contract)
with m4:
    st.metric("🌐 Servicio Internet", internet)

st.divider()

# ─── Gráficos del Modelo (si los archivos existen) ───────────────────────────
import os
has_fi  = os.path.exists("outputs/figures/feature_importance.png")
has_roc = os.path.exists("outputs/figures/curva_roc.png")

if has_fi or has_roc:
    st.markdown("### 🧠 Análisis del Modelo Predictivo")

    if has_fi and has_roc:
        col_fi, col_roc = st.columns(2)
        with col_fi:
            st.caption("Variables Clave (Feature Importance)")
            st.image("outputs/figures/feature_importance.png", width='stretch')
        with col_roc:
            st.caption("Curva ROC — Capacidad Discriminativa")
            st.image("outputs/figures/curva_roc.png", width='stretch')
    elif has_fi:
        st.image("outputs/figures/feature_importance.png", width='stretch')
    elif has_roc:
        st.image("outputs/figures/curva_roc.png", width='stretch')

st.caption("ChurnSense v2.0 · Proyecto Portfolio · Dataset: [Kaggle - Telecom Customer Churn](https://www.kaggle.com/datasets/dileep070/logisticregression-telecomcustomer-churmprediction)")
