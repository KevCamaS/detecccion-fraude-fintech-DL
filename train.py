from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.metrics import classification_metrics, format_percent
from src.model import NumpyMLPClassifier, StandardScalerLite, save_model
from src.synthetic_data import FEATURE_COLUMNS, baseline_rules, generate_synthetic_transactions, split_dataset


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"


def choose_threshold(y_true: np.ndarray, probas: np.ndarray) -> float:
    best_threshold = 0.50
    best_f1 = -1.0
    for threshold in np.linspace(0.25, 0.75, 101):
        pred = (probas >= threshold).astype(int)
        metrics = classification_metrics(y_true, pred, inference_ms=0)
        if metrics["f1_score"] > best_f1:
            best_f1 = float(metrics["f1_score"])
            best_threshold = float(threshold)
    return best_threshold


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    df = generate_synthetic_transactions(n_samples=12000, seed=42)
    train_df, val_df, test_df = split_dataset(df, seed=42)

    df.to_csv(DATA_DIR / "transacciones_sinteticas.csv", index=False)
    train_df.to_csv(DATA_DIR / "train.csv", index=False)
    val_df.to_csv(DATA_DIR / "validation.csv", index=False)
    test_df.to_csv(DATA_DIR / "test.csv", index=False)

    x_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df["fraude"].to_numpy(dtype=int)
    x_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_val = val_df["fraude"].to_numpy(dtype=int)
    x_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df["fraude"].to_numpy(dtype=int)

    scaler = StandardScalerLite()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)

    model = NumpyMLPClassifier(
        input_dim=len(FEATURE_COLUMNS),
        hidden_layers=(40, 20),
        learning_rate=0.018,
        epochs=1600,
        l2=0.0006,
        seed=42,
    )
    model.fit(x_train_scaled, y_train)

    val_probas = model.predict_proba(x_val_scaled)
    threshold = choose_threshold(y_val, val_probas)

    baseline_start = time.perf_counter()
    baseline_pred = baseline_rules(test_df)
    baseline_elapsed = time.perf_counter() - baseline_start
    baseline_ms = (baseline_elapsed / len(test_df)) * 1000

    dl_start = time.perf_counter()
    dl_pred = model.predict(x_test_scaled, threshold=threshold)
    dl_elapsed = time.perf_counter() - dl_start
    dl_ms = (dl_elapsed / len(test_df)) * 1000

    baseline_metrics = classification_metrics(y_test, baseline_pred, baseline_ms)
    dl_metrics = classification_metrics(y_test, dl_pred, dl_ms)

    metrics_payload = {
        "dataset": {
            "total_registros": int(len(df)),
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
            "tasa_fraude_total": round(float(df["fraude"].mean()), 4),
            "tipo_datos": "sinteticos",
            "semilla": 42,
        },
        "modelos": {
            "baseline_reglas": baseline_metrics,
            "deep_learning_mlp_numpy": dl_metrics,
        },
        "threshold_deep_learning": round(threshold, 4),
        "feature_columns": FEATURE_COLUMNS,
        "training_loss_inicio": round(float(model.history[0]), 6),
        "training_loss_final": round(float(model.history[-1]), 6),
    }

    with (ARTIFACTS_DIR / "metricas.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    save_model(
        ARTIFACTS_DIR / "modelo_mlp_numpy.pkl",
        model=model,
        scaler=scaler,
        threshold=threshold,
        feature_columns=FEATURE_COLUMNS,
    )

    summary = build_markdown_summary(metrics_payload)
    (ARTIFACTS_DIR / "resultados_resumen.md").write_text(summary, encoding="utf-8")
    print(summary)


def build_markdown_summary(metrics_payload: dict) -> str:
    dataset = metrics_payload["dataset"]
    baseline = metrics_payload["modelos"]["baseline_reglas"]
    dl = metrics_payload["modelos"]["deep_learning_mlp_numpy"]

    return f"""# Resultados experimentales del prototipo

Dataset sintetico:
- Total de transacciones: {dataset["total_registros"]}
- Entrenamiento: {dataset["train"]}
- Validacion: {dataset["validation"]}
- Prueba: {dataset["test"]}
- Tasa de fraude sintetico: {format_percent(dataset["tasa_fraude_total"])}

Comparacion principal:

| Metrica | Reglas base | Deep Learning MLP |
|---|---:|---:|
| Accuracy | {format_percent(baseline["accuracy"])} | {format_percent(dl["accuracy"])} |
| Precision | {format_percent(baseline["precision"])} | {format_percent(dl["precision"])} |
| Recall | {format_percent(baseline["recall"])} | {format_percent(dl["recall"])} |
| F1-score | {format_percent(baseline["f1_score"])} | {format_percent(dl["f1_score"])} |
| Tasa de falsos positivos | {format_percent(baseline["false_positive_rate"])} | {format_percent(dl["false_positive_rate"])} |
| Tasa de falsos negativos | {format_percent(baseline["false_negative_rate"])} | {format_percent(dl["false_negative_rate"])} |
| Error total | {format_percent(baseline["error_rate"])} | {format_percent(dl["error_rate"])} |
| Inferencia por transaccion | {baseline["inference_ms_per_tx"]:.4f} ms | {dl["inference_ms_per_tx"]:.4f} ms |

Conclusion experimental:
El prototipo simulado permite comparar un esquema tradicional basado en reglas frente a un modelo de Deep Learning entrenado con datos sinteticos. Los resultados sirven como validacion inicial de factibilidad tecnica, no como evidencia de despliegue real en una fintech.
"""


if __name__ == "__main__":
    main()

