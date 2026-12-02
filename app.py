# -*- coding: utf-8 -*-
"""Demo pública: propuesta Deep Learning antifraude (datos sintéticos)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Import explícito de clases antes del pickle (necesario en Streamlit Cloud).
from src.model import NumpyMLPClassifier, StandardScalerLite, load_model  # noqa: F401
from src.synthetic_data import FEATURE_COLUMNS, baseline_rules

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"
METRICS_PATH = ARTIFACTS_DIR / "metricas.json"
MODEL_PATH = ARTIFACTS_DIR / "modelo_mlp_numpy.pkl"
PREVIEW_PATH = DATA_DIR / "preview_25.csv"
DATA_PATH = DATA_DIR / "transacciones_sinteticas.csv"
PREVIEW_ROWS = 25

PRESETS = {
    "legitima": {
        "title": "Pago normal de un cliente",
        "values": {
            "monto": 85.0,
            "hora": 14,
            "confianza_dispositivo": 0.92,
            "antiguedad_cuenta_dias": 980,
            "transacciones_ultima_hora": 1,
            "intentos_fallidos_24h": 0,
            "distancia_geo_km": 12.0,
            "riesgo_comercio": 0.18,
            "nuevo_dispositivo": 0,
            "uso_vpn": 0,
            "operacion_extranjera": 0,
            "score_velocidad": 0.35,
        },
    },
    "fraude": {
        "title": "Operación sospechosa",
        "values": {
            "monto": 4200.0,
            "hora": 2,
            "confianza_dispositivo": 0.18,
            "antiguedad_cuenta_dias": 18,
            "transacciones_ultima_hora": 9,
            "intentos_fallidos_24h": 5,
            "distancia_geo_km": 1450.0,
            "riesgo_comercio": 0.88,
            "nuevo_dispositivo": 1,
            "uso_vpn": 1,
            "operacion_extranjera": 1,
            "score_velocidad": 2.40,
        },
    },
}

st.set_page_config(
    page_title="Propuesta antifraude con Deep Learning",
    page_icon=":shield:",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


@st.cache_data
def load_metrics() -> dict:
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_preview() -> pd.DataFrame:
    path = PREVIEW_PATH if PREVIEW_PATH.exists() else DATA_PATH
    return pd.read_csv(path, nrows=PREVIEW_ROWS)


@st.cache_resource
def load_model_artifact() -> dict:
    return load_model(MODEL_PATH)


def css() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #F7F9FC; }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 2.2rem;
            max-width: 860px;
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #Dbe4F0;
            border-radius: 16px;
            padding: 12px 14px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetric"] label {
            color: #64748B !important;
            font-size: 0.82rem !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-size: 1.35rem !important;
        }
        div.stButton > button {
            min-height: 52px;
            border-radius: 14px;
            font-weight: 700;
        }
        div.stButton > button[kind="primary"] {
            background: #1F4E79 !important;
            color: #FFFFFF !important;
            border: 2px solid #1F4E79 !important;
        }
        div.stButton > button[kind="secondary"] {
            background: #EEF2F7 !important;
            color: #334155 !important;
            border: 2px solid #CBD5E1 !important;
        }
        button[data-baseweb="tab"] {
            font-weight: 650;
        }
        .card {
            background: #FFFFFF;
            border: 1px solid #Dbe4F0;
            border-radius: 18px;
            padding: 16px 16px 14px 16px;
            margin-bottom: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .hero {
            background: linear-gradient(145deg, #0B1F3A, #1F4E79 60%, #2E6EA8);
            color: #FFFFFF;
            border-radius: 20px;
            padding: 18px 16px 16px 16px;
            margin-bottom: 12px;
        }
        .hero h1 {
            color: #FFFFFF !important;
            font-size: 1.35rem;
            line-height: 1.3;
            margin: 0 0 8px 0;
        }
        .hero p {
            margin: 0;
            color: rgba(255,255,255,0.92);
            font-size: 0.95rem;
            line-height: 1.45;
        }
        .pill {
            display: inline-block;
            margin: 10px 8px 0 0;
            padding: 5px 10px;
            border-radius: 999px;
            background: rgba(255,255,255,0.14);
            border: 1px solid rgba(255,255,255,0.25);
            font-size: 0.75rem;
        }
        .title {
            font-size: 1.05rem;
            font-weight: 800;
            color: #0F172A;
            margin: 2px 0 8px 0;
        }
        .muted { color: #64748B; font-size: 0.92rem; line-height: 1.45; }
        .ok {
            background: #166534;
            color: white;
            border-radius: 16px;
            padding: 16px;
            text-align: center;
            font-size: 1.2rem;
            font-weight: 800;
            margin: 8px 0 10px 0;
        }
        .fraud {
            background: #B91C1C;
            color: white;
            border-radius: 16px;
            padding: 16px;
            text-align: center;
            font-size: 1.2rem;
            font-weight: 800;
            margin: 8px 0 10px 0;
        }
        .chip {
            background: #EEF5FB;
            border: 1px solid #C9DCF0;
            color: #1F4E79;
            border-radius: 12px;
            padding: 9px 11px;
            margin-bottom: 7px;
            font-size: 0.9rem;
        }
        .compare {
            display: grid;
            grid-template-columns: 1fr;
            gap: 8px;
        }
        .compare-item {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 12px;
        }
        .compare-item b { color: #0F172A; }
        .foot {
            color: #94A3B8;
            font-size: 0.8rem;
            text-align: center;
            margin-top: 18px;
        }
        @media (max-width: 640px) {
            .hero h1 { font-size: 1.18rem; }
            .ok, .fraud { font-size: 1.05rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def predict_dl(values: dict[str, float]) -> tuple[float, int, float]:
    artifact = load_model_artifact()
    model = artifact["model"]
    scaler = artifact["scaler"]
    threshold = float(artifact["threshold"])
    cols = artifact["feature_columns"]
    x = np.array([[values[c] for c in cols]], dtype=float)
    proba = float(model.predict_proba(scaler.transform(x))[0])
    return proba, int(proba >= threshold), threshold


def predict_rules(values: dict[str, float]) -> int:
    return int(baseline_rules(pd.DataFrame([values]))[0])


def risk_signals(values: dict[str, float]) -> list[str]:
    out: list[str] = []
    if values["monto"] >= 1500:
        out.append(f"Monto alto: S/ {values['monto']:.0f}")
    if values["hora"] <= 5 or values["hora"] >= 23:
        out.append(f"Hora poco habitual: {int(values['hora'])}:00")
    if values["confianza_dispositivo"] <= 0.45:
        out.append("El celular/dispositivo no parece confiable")
    if values["antiguedad_cuenta_dias"] <= 60:
        out.append("La cuenta es muy nueva")
    if values["transacciones_ultima_hora"] >= 5:
        out.append("Muchas operaciones en poco tiempo")
    if values["intentos_fallidos_24h"] >= 2:
        out.append("Hubo intentos fallidos recientes")
    if values["distancia_geo_km"] >= 400:
        out.append("La operación ocurre lejos de lo habitual")
    if values["riesgo_comercio"] >= 0.55:
        out.append("El comercio tiene alto riesgo")
    if values["nuevo_dispositivo"] == 1:
        out.append("Se usa un dispositivo nuevo")
    if values["uso_vpn"] == 1:
        out.append("Se detecta uso de VPN")
    if values["operacion_extranjera"] == 1:
        out.append("La operación es desde el extranjero")
    if values["score_velocidad"] >= 1.5:
        out.append("La velocidad de las operaciones es alta")
    if not out:
        out.append("El comportamiento se ve normal")
    return out


def comparison_bar(metrics: dict) -> go.Figure:
    rules = metrics["modelos"]["baseline_reglas"]
    dl = metrics["modelos"]["deep_learning_mlp_numpy"]
    labels = ["Aciertos\ngenerales", "Cuando marca\nfraude, acierta", "Fraudes\nque detecta", "Equilibrio\n(F1)"]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Método antiguo (reglas)",
            x=labels,
            y=[rules["accuracy"], rules["precision"], rules["recall"], rules["f1_score"]],
            text=[pct(v) for v in [rules["accuracy"], rules["precision"], rules["recall"], rules["f1_score"]]],
            textposition="outside",
            marker_color="#94A3B8",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Propuesta (Deep Learning)",
            x=labels,
            y=[dl["accuracy"], dl["precision"], dl["recall"], dl["f1_score"]],
            text=[pct(v) for v in [dl["accuracy"], dl["precision"], dl["recall"], dl["f1_score"]]],
            textposition="outside",
            marker_color="#1F4E79",
        )
    )
    fig.update_layout(
        barmode="group",
        yaxis=dict(tickformat=".0%", range=[0, 1.25], title=""),
        height=390,
        margin=dict(l=8, r=8, t=20, b=8),
        legend=dict(orientation="h", y=1.16, x=0),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=11, color="#334155"),
    )
    return fig


def confusion_figure(counts: dict[str, int], title: str) -> go.Figure:
    z = [[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Dijo: normal", "Dijo: fraude"],
            y=["Era: normal", "Era: fraude"],
            colorscale=[[0, "#EFF6FF"], [1, "#1F4E79"]],
            text=[[str(counts["tn"]), str(counts["fp"])], [str(counts["fn"]), str(counts["tp"])]],
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#0F172A")),
        height=300,
        margin=dict(l=8, r=8, t=45, b=8),
        font=dict(size=11, color="#334155"),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    return fig


def init_state() -> None:
    if "form_values" not in st.session_state:
        st.session_state.form_values = dict(PRESETS["legitima"]["values"])
    if "selected_case" not in st.session_state:
        st.session_state.selected_case = "legitima"


def apply_preset(name: str) -> None:
    st.session_state.selected_case = name
    st.session_state.form_values = dict(PRESETS[name]["values"])
    for key, value in PRESETS[name]["values"].items():
        st.session_state[f"w_{key}"] = value


css()
init_state()

st.markdown(
    """
    <div class="hero">
      <h1>¿Cómo detectar fraude en banca digital sin bloquear al cliente de más?</h1>
      <p>
        Esta demo muestra una <b>propuesta</b> con Deep Learning para clasificar una operación
        como <b>normal</b> o <b>fraude</b>, frente a un método antiguo basado en reglas fijas.
      </p>
      <span class="pill">Propuesta académica</span>
      <span class="pill">Datos de laboratorio</span>
      <span class="pill">No es producción real</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if not METRICS_PATH.exists() or not MODEL_PATH.exists():
    st.error("Faltan archivos del modelo (`artifacts/`). Ejecuta `python train.py` y vuelve a abrir la app.")
    st.stop()

try:
    metrics = load_metrics()
    _ = load_model_artifact()
except Exception as exc:  # noqa: BLE001
    st.error("No se pudo cargar el prototipo en este entorno.")
    st.exception(exc)
    st.stop()

dataset = metrics["dataset"]
rules = metrics["modelos"]["baseline_reglas"]
dl = metrics["modelos"]["deep_learning_mlp_numpy"]
threshold = float(metrics.get("threshold_deep_learning", 0.5))

c1, c2 = st.columns(2)
with c1:
    st.metric("Operaciones analizadas", f"{dataset['total_registros']:,}")
with c2:
    st.metric("Fraude simulado", pct(dataset["tasa_fraude_total"]))
c3, c4 = st.columns(2)
with c3:
    st.metric("Mejora clave (F1)", f"{pct(rules['f1_score'])} → {pct(dl['f1_score'])}")
with c4:
    st.metric("Punto de corte", f"{threshold:.2f}")

# Importante en Streamlit Cloud: NO usar st.tabs con todo el contenido a la vez
# (renderiza Plotly y tablas de todas las pestañas en cada carga y se queda colgado).
section = st.radio(
    "Sección",
    ["Probar ahora", "Por qué es mejor", "Datos usados", "Cómo funciona", "Visión a futuro"],
    horizontal=True,
    label_visibility="collapsed",
)

# ---------------- SECCIÓN 1 ----------------
if section == "Probar ahora":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">Prueba en 10 segundos</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="muted">Elige un caso. La propuesta calcula una probabilidad de fraude. '
        "Si esa probabilidad es mayor o igual al punto de corte, marca <b>FRAUDE</b>; si no, "
        "<b>NORMAL</b>.</p>",
        unsafe_allow_html=True,
    )

    selected = st.session_state.get("selected_case", "legitima")
    b1, b2 = st.columns(2)
    with b1:
        if st.button(
            "✓ Caso normal" if selected == "legitima" else "Caso normal",
            use_container_width=True,
            type="primary" if selected == "legitima" else "secondary",
            key="btn_caso_normal",
        ):
            apply_preset("legitima")
            st.rerun()
    with b2:
        if st.button(
            "✓ Caso sospechoso" if selected == "fraude" else "Caso sospechoso",
            use_container_width=True,
            type="primary" if selected == "fraude" else "secondary",
            key="btn_caso_sospechoso",
        ):
            apply_preset("fraude")
            st.rerun()

    if selected == "legitima":
        st.caption("Seleccionado: **Caso normal** (pago habitual de un cliente).")
    else:
        st.caption("Seleccionado: **Caso sospechoso** (operación de alto riesgo).")
    st.markdown("</div>", unsafe_allow_html=True)

    for key, value in st.session_state.form_values.items():
        wkey = f"w_{key}"
        if wkey not in st.session_state:
            st.session_state[wkey] = value

    with st.expander("Ver / editar detalles de la operación", expanded=False):
        st.slider("Monto (S/)", 5.0, 6500.0, step=5.0, key="w_monto")
        st.slider("Hora", 0, 23, key="w_hora")
        st.slider("Confianza del dispositivo", 0.0, 1.0, step=0.01, key="w_confianza_dispositivo")
        st.slider("Antigüedad de la cuenta (días)", 1, 2500, key="w_antiguedad_cuenta_dias")
        st.slider("Operaciones en la última hora", 0, 15, key="w_transacciones_ultima_hora")
        st.slider("Intentos fallidos en 24h", 0, 8, key="w_intentos_fallidos_24h")
        st.slider("Distancia geográfica (km)", 0.0, 2500.0, step=10.0, key="w_distancia_geo_km")
        st.slider("Riesgo del comercio", 0.0, 1.0, step=0.01, key="w_riesgo_comercio")
        st.selectbox("¿Dispositivo nuevo? (0=no, 1=sí)", [0, 1], key="w_nuevo_dispositivo")
        st.selectbox("¿Usa VPN? (0=no, 1=sí)", [0, 1], key="w_uso_vpn")
        st.selectbox("¿Operación en el extranjero? (0=no, 1=sí)", [0, 1], key="w_operacion_extranjera")
        st.slider("Velocidad de operaciones", 0.0, 3.0, step=0.01, key="w_score_velocidad")

    values = {col: float(st.session_state[f"w_{col}"]) for col in FEATURE_COLUMNS}
    st.session_state.form_values = values
    probability, pred_dl, thr = predict_dl(values)
    pred_rules = predict_rules(values)
    signals = risk_signals(values)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">Resultado de la propuesta (Deep Learning)</div>', unsafe_allow_html=True)
    if pred_dl == 1:
        st.markdown('<div class="fraud">ALERTA: POSIBLE FRAUDE</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="ok">OPERACIÓN NORMAL</div>', unsafe_allow_html=True)

    k1, k2, k3 = st.columns(3)
    with k1:
        st.metric("Probabilidad de fraude", pct(probability))
    with k2:
        st.metric("Punto de corte", f"{thr:.2f}")
    with k3:
        st.metric("Decisión", "Fraude" if pred_dl == 1 else "Normal")
    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        "Regla simple: si la probabilidad es mayor o igual al punto de corte → fraude; si es menor → normal."
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">Comparación con el método antiguo (reglas)</div>', unsafe_allow_html=True)
    if pred_rules == 1:
        st.markdown('<div class="fraud">REGLAS: FRAUDE</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="ok">REGLAS: NORMAL</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="muted">Las reglas fijas suelen ser rígidas: a veces dejan pasar fraude o no se adaptan bien a patrones nuevos.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">¿Qué está mirando el modelo?</div>', unsafe_allow_html=True)
    for s in signals:
        st.markdown(f'<div class="chip">• {s}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- SECCIÓN 2 ----------------
elif section == "Por qué es mejor":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">La propuesta mejora lo que más importa</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="muted">En fraude no basta “acertar en general”. Hay que detectar fraudes reales '
        "sin perder el equilibrio. Por eso el indicador clave es el <b>F1</b>.</p>",
        unsafe_allow_html=True,
    )
    a1, a2 = st.columns(2)
    with a1:
        st.metric("Método antiguo (F1)", pct(rules["f1_score"]))
        st.metric("Fraudes que detecta", pct(rules["recall"]))
    with a2:
        st.metric("Propuesta Deep Learning (F1)", pct(dl["f1_score"]))
        st.metric("Fraudes que detecta", pct(dl["recall"]))
    st.markdown("</div>", unsafe_allow_html=True)

    st.plotly_chart(comparison_bar(metrics), use_container_width=True, config={"displayModeBar": False})

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">Interpretación de resultados</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
<div class="compare">
  <div class="compare-item"><b>Método basado en reglas:</b> alcanza una exactitud general de {pct(rules['accuracy'])},
  pero su capacidad de detectar fraude es de {pct(rules['recall'])}.</div>
  <div class="compare-item"><b>Modelo Deep Learning:</b> eleva la detección de fraude a {pct(dl['recall'])}
  y mejora el F1-score de {pct(rules['f1_score'])} a {pct(dl['f1_score'])}.</div>
  <div class="compare-item"><b>Implicancia:</b> en el escenario simulado, el modelo propuesto reduce el riesgo de dejar pasar operaciones fraudulentas
  frente a un esquema tradicional de reglas.</div>
</div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.plotly_chart(
        confusion_figure(rules["confusion_matrix"], "Método antiguo (reglas)"),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    st.plotly_chart(
        confusion_figure(dl["confusion_matrix"], "Propuesta (Deep Learning)"),
        use_container_width=True,
        config={"displayModeBar": False},
    )

# ---------------- SECCIÓN 3 ----------------
elif section == "Datos usados":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">Datos de laboratorio (sintéticos)</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="muted">Se usaron datos simulados para demostrar la propuesta sin exponer información real de clientes.</p>',
        unsafe_allow_html=True,
    )
    d1, d2 = st.columns(2)
    with d1:
        st.metric("Total de operaciones", f"{dataset['total_registros']:,}")
        st.metric("Distribución", "70% entrena / 15% valida / 15% prueba")
    with d2:
        st.metric("Porcentaje de fraude", pct(dataset["tasa_fraude_total"]))
        st.metric("Modelo usado", "Red neuronal MLP")
    st.success(
        f"Aquí solo se muestra una vista previa de {PREVIEW_ROWS} filas (de {dataset['total_registros']:,}). "
        "No se listan las 12 000 completas para que la página cargue rápido y se vea bien en el celular."
    )
    df_preview = load_preview()
    st.dataframe(df_preview.head(PREVIEW_ROWS), use_container_width=True, height=300)
    st.caption("Variables observadas: " + ", ".join(FEATURE_COLUMNS))
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- SECCIÓN 4 ----------------
elif section == "Cómo funciona":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">Cómo funciona la propuesta</div>', unsafe_allow_html=True)
    st.markdown(
        """
1. Entra una operación digital (monto, hora, dispositivo, VPN, etc.).  
2. El modelo Deep Learning combina esas señales.  
3. Entrega una **probabilidad de fraude**.  
4. Se compara con un **punto de corte**.  
5. Resultado final: **NORMAL** o **FRAUDE**.
        """
    )
    st.info(
        "La propuesta aplica Deep Learning al contexto de banca digital Fintech, "
        "comparándolo con un esquema de reglas mediante métricas de clasificación."
    )
    st.warning(
        "Alcance actual: prototipo académico con datos sintéticos. "
        "No corresponde a una implementación en producción."
    )
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- SECCIÓN 5 ----------------
elif section == "Visión a futuro":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">Recomendaciones y visión de escalamiento</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="muted">Esta demo es el punto de partida. La propuesta puede crecer hasta convertirse '
        "en una capa de seguridad útil para Fintech, banca digital y, con madurez, a escala nacional e internacional.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">1) Integrar un LLM (asistente inteligente)</div>', unsafe_allow_html=True)
    st.markdown(
        """
Cuando el modelo marque un **verdadero positivo** (caso sospechoso/fraude confirmable), un LLM podría:

- Redactar un **resumen claro** del caso para el analista de seguridad.
- Explicar **por qué** se marcó (dispositivo nuevo, VPN, monto alto, etc.).
- Proponer **acciones recomendadas** (revisar, contactar cliente, bloquear temporalmente).
- Generar una **bitácora automática** para auditoría y cumplimiento.

Así, el área de seguridad no solo ve “FRAUDE”, sino una explicación útil para decidir rápido.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">2) App interna para el equipo de seguridad</div>', unsafe_allow_html=True)
    st.markdown(
        """
A gran escala, la propuesta se complementaría con una aplicación interna que muestre:

- Clasificaciones del día: **normales**, **sospechosas** y **fraudulentas**.
- Detalle de cada alerta (probabilidad, señales, historial).
- Indicadores diarios/semanales para la jefatura del área.
- Seguimiento de casos resueltos vs pendientes.

El responsable de seguridad vería el panorama completo y tomaría decisiones con evidencia.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">3) Encaje con sistemas actuales de banca digital</div>', unsafe_allow_html=True)
    st.markdown(
        """
No busca reemplazar todo de golpe. Puede **complementar** lo que ya usan Fintech y bancos digitales:

- Se conecta al flujo de transacciones existentes.
- Mejora la detección frente a reglas rígidas.
- Reduce fraudes no detectados y ayuda a cuidar la experiencia del cliente.

Si funciona bien en una entidad, la misma metodología puede replicarse en otras similares.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="title">4) Escalabilidad: de una Fintech a nivel nacional y global</div>', unsafe_allow_html=True)
    st.markdown(
        """
**Ruta de crecimiento propuesta:**

1. **Una Fintech / un banco digital** → validación real con datos anonimizados.  
2. **Varias entidades similares** → misma metodología, adaptación por contexto.  
3. **Nivel nacional** → más seguridad en el ecosistema de pagos del país.  
4. **Nivel internacional** → escalado controlado, con estándares de privacidad y auditoría.

La clave no es “un modelo aislado”, sino una **solución segura, beneficiosa y escalable** que pueda replicarse.
        """
    )
    st.success(
        "En síntesis: el prototipo valida la viabilidad técnica en laboratorio; "
        "la misma base metodológica puede proyectarse hacia una o varias entidades, "
        "con potencial de escalamiento nacional e internacional."
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    '<div class="foot">Propuesta académica · Universidad Nacional de Cañete · Prototipo de laboratorio</div>',
    unsafe_allow_html=True,
)
