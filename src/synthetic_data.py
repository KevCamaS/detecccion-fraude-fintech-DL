from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "monto",
    "hora",
    "confianza_dispositivo",
    "antiguedad_cuenta_dias",
    "transacciones_ultima_hora",
    "intentos_fallidos_24h",
    "distancia_geo_km",
    "riesgo_comercio",
    "nuevo_dispositivo",
    "uso_vpn",
    "operacion_extranjera",
    "score_velocidad",
]


def generate_synthetic_transactions(n_samples: int = 12000, seed: int = 42) -> pd.DataFrame:
    """Create a controlled synthetic fintech transaction dataset.

    The labels are generated from a latent risk function so the prototype can
    measure real metrics without exposing actual customers or banking records.
    """
    rng = np.random.default_rng(seed)

    monto = rng.lognormal(mean=3.55, sigma=1.05, size=n_samples)
    monto = np.clip(monto, 5, 6500)

    hora = rng.integers(0, 24, size=n_samples)
    confianza_dispositivo = rng.beta(6, 2, size=n_samples)
    antiguedad_cuenta_dias = rng.gamma(shape=4.0, scale=120.0, size=n_samples)
    antiguedad_cuenta_dias = np.clip(antiguedad_cuenta_dias, 1, 2500)

    transacciones_ultima_hora = rng.poisson(lam=1.4, size=n_samples)
    intentos_fallidos_24h = rng.poisson(lam=0.35, size=n_samples)
    distancia_geo_km = rng.exponential(scale=70, size=n_samples)
    distancia_geo_km = np.clip(distancia_geo_km, 0, 2500)

    riesgo_comercio = rng.beta(2.2, 4.8, size=n_samples)
    nuevo_dispositivo = rng.binomial(1, 0.18, size=n_samples)
    uso_vpn = rng.binomial(1, 0.09, size=n_samples)
    operacion_extranjera = rng.binomial(1, 0.07, size=n_samples)

    score_velocidad = (
        0.55 * np.log1p(transacciones_ultima_hora)
        + 0.30 * np.log1p(intentos_fallidos_24h)
        + 0.15 * rng.normal(0, 1, size=n_samples)
    )
    score_velocidad = np.clip(score_velocidad, 0, None)

    noche = ((hora <= 5) | (hora >= 23)).astype(float)
    monto_alto = np.log1p(monto) / np.log1p(6500)
    cuenta_nueva = 1 - np.minimum(antiguedad_cuenta_dias / 900, 1)
    distancia_norm = np.log1p(distancia_geo_km) / np.log1p(2500)

    latent_risk = (
        1.65 * monto_alto
        + 1.25 * (1 - confianza_dispositivo)
        + 1.10 * cuenta_nueva
        + 1.00 * np.minimum(transacciones_ultima_hora / 8, 1)
        + 0.95 * np.minimum(intentos_fallidos_24h / 5, 1)
        + 0.85 * distancia_norm
        + 1.30 * riesgo_comercio
        + 0.80 * nuevo_dispositivo
        + 0.70 * uso_vpn
        + 0.75 * operacion_extranjera
        + 0.45 * noche
        + 0.30 * score_velocidad
        + rng.normal(0, 0.10, size=n_samples)
    )

    # The threshold fixes an imbalanced but learnable fraud scenario. A small
    # label-noise rate keeps the experiment realistic without making it random.
    threshold = np.quantile(latent_risk, 0.90)
    fraude = (latent_risk >= threshold).astype(int)
    noise_mask = rng.random(n_samples) < 0.002
    fraude[noise_mask] = 1 - fraude[noise_mask]

    df = pd.DataFrame(
        {
            "monto": monto.round(2),
            "hora": hora,
            "confianza_dispositivo": confianza_dispositivo.round(4),
            "antiguedad_cuenta_dias": antiguedad_cuenta_dias.round(0),
            "transacciones_ultima_hora": transacciones_ultima_hora,
            "intentos_fallidos_24h": intentos_fallidos_24h,
            "distancia_geo_km": distancia_geo_km.round(2),
            "riesgo_comercio": riesgo_comercio.round(4),
            "nuevo_dispositivo": nuevo_dispositivo,
            "uso_vpn": uso_vpn,
            "operacion_extranjera": operacion_extranjera,
            "score_velocidad": score_velocidad.round(4),
            "fraude": fraude,
        }
    )
    return df


def split_dataset(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(df))
    train_end = int(len(df) * train_size)
    val_end = train_end + int(len(df) * val_size)
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def baseline_rules(df: pd.DataFrame) -> np.ndarray:
    """Simple rule-based pre-test used as baseline."""
    risk_points = (
        (df["monto"] > 850).astype(int)
        + (df["confianza_dispositivo"] < 0.45).astype(int)
        + (df["transacciones_ultima_hora"] >= 4).astype(int)
        + (df["intentos_fallidos_24h"] >= 2).astype(int)
        + (df["distancia_geo_km"] > 450).astype(int)
        + (df["riesgo_comercio"] > 0.62).astype(int)
        + (df["nuevo_dispositivo"] == 1).astype(int)
        + (df["uso_vpn"] == 1).astype(int)
        + (df["operacion_extranjera"] == 1).astype(int)
        + (((df["hora"] <= 5) | (df["hora"] >= 23)).astype(int))
    )
    return (risk_points >= 4).astype(int).to_numpy()

