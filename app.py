from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.model import load_model
from src.synthetic_data import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"
METRICS_PATH = ARTIFACTS_DIR / "metricas.json"
MODEL_PATH = ARTIFACTS_DIR / "modelo_mlp_numpy.pkl"
DATA_PATH = DATA_DIR / "transacciones_sinteticas.csv"


st.set_page_config(
    page_title="Prototipo Deep Learning Antifraude",
    page_icon="DL",
    layout="wide",
)


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


@st.cache_data
def load_metrics() -> dict:
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model_artifact() -> dict:
    return load_model(MODEL_PATH)


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label=label, value=value, help=help_text)


def confusion_figure(counts: dict[str, int], title: str) -> go.Figure:
    z = [[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Pred: Legitima", "Pred: Fraude"],
            y=["Real: Legitima", "Real: Fraude"],
            colorscale="Blues",
            text=z,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig.update_layout(title=title, height=360, margin=dict(l=20, r=20, t=60, b=20))
    return fig


def comparison_bar(metrics: dict) -> go.Figure:
    baseline = metrics["modelos"]["baseline_reglas"]
    dl = metrics["modelos"]["deep_learning_mlp_numpy"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    baseline_values = [baseline["accuracy"], baseline["precision"], baseline["recall"], baseline["f1_score"]]
    dl_values = [dl["accuracy"], dl["precision"], dl["recall"], dl["f1_score"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Reglas base", x=labels, y=baseline_values, text=[pct(v) for v in baseline_values]))
    fig.add_trace(go.Bar(name="Deep Learning", x=labels, y=dl_values, text=[pct(v) for v in dl_values]))
    fig.update_layout(
        barmode="group",
        yaxis=dict(tickformat=".0%", range=[0, 1]),
        height=380,
        title="Comparacion de desempeno",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def predict_transaction(values: dict[str, float]) -> tuple[float, int]:
    artifact = load_model_artifact()
    model = artifact["model"]
    scaler = artifact["scaler"]
    threshold = artifact["threshold"]
    feature_columns = artifact["feature_columns"]
    x = np.array([[values[col] for col in feature_columns]], dtype=float)
    x_scaled = scaler.transform(x)
    probability = float(model.predict_proba(x_scaled)[0])
    prediction = int(probability >= threshold)
    return probability, prediction


def missing_artifacts_message() -> None:
    st.error("Faltan artefactos del modelo. Ejecuta primero `python train.py` desde la carpeta del prototipo.")
    st.code("python train.py\nstreamlit run app.py", language="powershell")


st.title("Prototipo simulado de deteccion de fraude con Deep Learning")
st.caption("Validacion experimental con datos sinteticos para banca digital fintech")

if not METRICS_PATH.exists() or not MODEL_PATH.exists() or not DATA_PATH.exists():
    missing_artifacts_message()
    st.stop()

metrics = load_metrics()
df = load_dataset()

dataset = metrics["dataset"]
baseline = metrics["modelos"]["baseline_reglas"]
dl = metrics["modelos"]["deep_learning_mlp_numpy"]

tab1, tab2, tab3, tab4 = st.tabs(["Resumen", "Resultados", "Demo interactiva", "Metodologia"])

with tab1:
    st.subheader("Contexto del prototipo")
    st.write(
        "Este prototipo acompana el articulo cientifico como una prueba de concepto. "
        "No utiliza datos reales de clientes ni de una fintech; genera transacciones sinteticas "
        "para validar la factibilidad tecnica de detectar fraude con una red neuronal profunda ligera."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Transacciones sinteticas", f"{dataset['total_registros']:,}")
    with c2:
        metric_card("Tasa de fraude", pct(dataset["tasa_fraude_total"]))
    with c3:
        metric_card("Modelo evaluado", "MLP NumPy")
    with c4:
        metric_card("Particion", "70/15/15")

    st.info(
        "Mensaje para defensa: los resultados son experimentales dentro de un entorno simulado. "
        "Sirven para demostrar viabilidad inicial antes de una futura validacion con datos reales anonimizados."
    )

    st.subheader("Vista del dataset sintetico")
    st.dataframe(df.head(20), use_container_width=True)

with tab2:
    st.subheader("Resultados experimentales")
    st.plotly_chart(comparison_bar(metrics), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Sistema base de reglas")
        metric_card("Precision", pct(baseline["precision"]))
        metric_card("Recall", pct(baseline["recall"]))
        metric_card("F1-score", pct(baseline["f1_score"]))
        metric_card("Error total", pct(baseline["error_rate"]))
        metric_card("Inferencia", f"{baseline['inference_ms_per_tx']:.4f} ms/tx")
        st.plotly_chart(confusion_figure(baseline["confusion_matrix"], "Matriz de confusion - Reglas"), use_container_width=True)

    with col_b:
        st.markdown("### Modelo Deep Learning")
        metric_card("Precision", pct(dl["precision"]))
        metric_card("Recall", pct(dl["recall"]))
        metric_card("F1-score", pct(dl["f1_score"]))
        metric_card("Error total", pct(dl["error_rate"]))
        metric_card("Inferencia", f"{dl['inference_ms_per_tx']:.4f} ms/tx")
        st.plotly_chart(confusion_figure(dl["confusion_matrix"], "Matriz de confusion - Deep Learning"), use_container_width=True)

    st.markdown("### Lectura rapida para el articulo")
    st.write(
        f"El modelo Deep Learning obtuvo precision de {pct(dl['precision'])}, recall de {pct(dl['recall'])}, "
        f"F1-score de {pct(dl['f1_score'])}, tasa de falsos positivos de {pct(dl['false_positive_rate'])}, "
        f"tasa de falsos negativos de {pct(dl['false_negative_rate'])} y tiempo promedio de inferencia de "
        f"{dl['inference_ms_per_tx']:.4f} ms por transaccion sintetica."
    )

with tab3:
    st.subheader("Clasificador de transaccion sintetica")
    st.write("Modifica los valores y observa la probabilidad estimada de fraude.")

    left, right = st.columns(2)
    with left:
        monto = st.slider("Monto de la transaccion (S/)", 5.0, 6500.0, 420.0, 5.0)
        hora = st.slider("Hora del dia", 0, 23, 22)
        confianza_dispositivo = st.slider("Confianza del dispositivo", 0.0, 1.0, 0.42, 0.01)
        antiguedad_cuenta_dias = st.slider("Antiguedad de cuenta (dias)", 1, 2500, 120)
        transacciones_ultima_hora = st.slider("Transacciones en la ultima hora", 0, 15, 4)
        intentos_fallidos_24h = st.slider("Intentos fallidos en 24h", 0, 8, 2)
    with right:
        distancia_geo_km = st.slider("Distancia geografica simulada (km)", 0.0, 2500.0, 520.0, 10.0)
        riesgo_comercio = st.slider("Riesgo del comercio", 0.0, 1.0, 0.62, 0.01)
        nuevo_dispositivo = st.selectbox("Nuevo dispositivo", [0, 1], index=1)
        uso_vpn = st.selectbox("Uso de VPN/proxy", [0, 1], index=1)
        operacion_extranjera = st.selectbox("Operacion extranjera", [0, 1], index=0)
        score_velocidad = st.slider("Score de velocidad transaccional", 0.0, 3.0, 1.25, 0.01)

    values = {
        "monto": monto,
        "hora": hora,
        "confianza_dispositivo": confianza_dispositivo,
        "antiguedad_cuenta_dias": antiguedad_cuenta_dias,
        "transacciones_ultima_hora": transacciones_ultima_hora,
        "intentos_fallidos_24h": intentos_fallidos_24h,
        "distancia_geo_km": distancia_geo_km,
        "riesgo_comercio": riesgo_comercio,
        "nuevo_dispositivo": nuevo_dispositivo,
        "uso_vpn": uso_vpn,
        "operacion_extranjera": operacion_extranjera,
        "score_velocidad": score_velocidad,
    }
    probability, prediction = predict_transaction(values)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        metric_card("Probabilidad estimada de fraude", pct(probability))
    with c2:
        if prediction == 1:
            st.error("Clasificacion: FRAUDE")
        else:
            st.success("Clasificacion: LEGITIMA")

    st.progress(min(max(probability, 0.0), 1.0))

with tab4:
    st.subheader("Metodologia experimental simulada")
    st.markdown(
        """
1. Se generan transacciones sinteticas con variables representativas: monto, hora, confianza del dispositivo, intentos fallidos, distancia geografica, riesgo del comercio y senales de uso de VPN o dispositivo nuevo.
2. Se divide el dataset en 70% entrenamiento, 15% validacion y 15% prueba.
3. Se evalua un sistema base de reglas como pre-test.
4. Se entrena una red neuronal MLP con dos capas ocultas como post-test.
5. Se comparan metricas de precision, recall, F1-score, falsos positivos, falsos negativos y tiempo de inferencia.
        """
    )

    st.warning(
        "Limitacion: estos resultados no representan una implementacion real en una fintech. "
        "Son una validacion inicial con datos sinteticos para sustentar la propuesta del articulo."
    )

    st.subheader("Variables utilizadas")
    st.write(", ".join(FEATURE_COLUMNS))

