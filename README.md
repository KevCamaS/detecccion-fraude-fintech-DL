# Detección de fraude en banca digital Fintech con Deep Learning

**Propuesta académica / prototipo de laboratorio.**  
Simula un escenario Fintech con **datos sintéticos** y compara un esquema base de reglas frente a una red neuronal profunda ligera implementada con **NumPy**.

> **Alcance:** validación experimental preliminar de una **propuesta** (aún **no** implementada en una Fintech real).  
> No utiliza datos reales de clientes ni representa un despliegue en producción.

## Repositorio

https://github.com/KevCamaS/detecccion-fraude-fintech-DL

## Objetivo de la propuesta

Ilustrar la viabilidad técnica de un modelo basado en Deep Learning para mejorar la detección de fraude frente a un sistema tradicional basado en reglas, evaluando precisión, errores de clasificación, tiempo de inferencia y generalización sobre datos no vistos **en un entorno simulado**.

## Qué incluye

- Generación de dataset sintético transaccional (12 000 registros).
- Esquema base de reglas para preprueba (O₁).
- Red neuronal MLP con dos capas ocultas para posprueba (O₂).
- Métricas: accuracy, precision, recall, F1-score, tasas FP/FN y tiempo de inferencia.
- Matrices de confusión comparativas.
- Aplicación interactiva en Streamlit para explorar resultados y probar transacciones **simuladas**.

## Resultados del prototipo (conjunto de prueba sintético)

| Métrica | Reglas base | Deep Learning MLP |
|---|---:|---:|
| Accuracy | 90.50% | **95.22%** |
| F1-score | 5.52% | **72.78%** |
| Error total | 9.50% | **4.78%** |
| Falsos positivos | 0.00% | 1.54% |
| Inferencia por transacción | 0.0021 ms | **0.0004 ms** |

El esquema de reglas muestra alta exactitud aparente, pero un recall muy bajo (2.84%), lo que evidencia limitaciones ante fraude en escenarios desbalanceados. El modelo de Deep Learning mejora el equilibrio entre detección y error **en laboratorio**.

## Estructura

```text
.
├── app.py                  # Demo interactiva con Streamlit
├── train.py                # Entrenamiento y evaluación del prototipo
├── requirements.txt
├── src/
│   ├── synthetic_data.py   # Datos sintéticos y reglas base
│   ├── model.py            # MLP con NumPy
│   └── metrics.py          # Métricas y matriz de confusión
├── data/                   # Dataset sintético generado
└── artifacts/              # Modelo entrenado y métricas exportadas
```

## Requisitos

- Python 3.10+
- Dependencias en `requirements.txt`

## Instalación y ejecución (demo de la propuesta)

```powershell
cd prototipo_fraude_dl
python -m pip install -r requirements.txt
python train.py
streamlit run app.py
```

Después de `train.py` se generan o actualizan:

- `data/transacciones_sinteticas.csv`
- `artifacts/modelo_mlp_numpy.pkl`
- `artifacts/metricas.json`
- `artifacts/resultados_resumen.md`

## Pasos para ejemplificar el uso del modelo (propuesta)

1. **Clonar o abrir** el repositorio y crear un entorno Python.
2. **Instalar** dependencias con `pip install -r requirements.txt`.
3. **Entrenar / evaluar** con `python train.py` (genera datos sintéticos y métricas O₁ vs O₂).
4. **Abrir la demo** con `streamlit run app.py`.
5. **Comparar métricas** reglas vs Deep Learning (accuracy, F1, error, latencia).
6. **Probar una transacción simulada** en la interfaz (legítima vs sospechosa) y explicar la clasificación.
7. **Aclarar al evaluador** que es evidencia de viabilidad de la **propuesta**, no un sistema en producción.

## Variables del dataset sintético

`monto`, `hora`, `confianza_dispositivo`, `antiguedad_cuenta_dias`, `transacciones_ultima_hora`, `intentos_fallidos_24h`, `distancia_geo_km`, `riesgo_comercio`, `nuevo_dispositivo`, `uso_vpn`, `operacion_extranjera`, `score_velocidad`.

## Metodología resumida (propuesta)

1. Generación de transacciones sintéticas con tasa de fraude controlada (~10%).
2. Partición 70% entrenamiento / 15% validación / 15% prueba.
3. Comparación preprueba (reglas) vs posprueba (Deep Learning).
4. Evaluación con métricas orientadas a fraude y matriz de confusión.

## Limitaciones

- Los datos son sintéticos; la generalización a una Fintech real requiere validación con datos anonimizados y autorización institucional.
- El prototipo es una prueba de concepto académica de la **propuesta**, no un sistema antifraude operativo.

## Autor

**Kevin Anthony Cama Sánchez**  
Ingeniería de Sistemas — Universidad Nacional de Cañete

## Licencia

Uso académico y de portfolio. Consultar al autor antes de reutilizar el código en producción.
