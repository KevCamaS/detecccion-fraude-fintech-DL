# Deteccion de fraude en banca digital fintech con Deep Learning

Prototipo academico de investigacion aplicada para detectar y clasificar fraude transaccional en plataformas de banca digital. Simula un escenario fintech con **datos sinteticos** y compara un esquema base de reglas frente a una red neuronal profunda ligera implementada con **NumPy**.

> **Alcance:** validacion experimental inicial con datos simulados. No utiliza datos reales de clientes ni representa un despliegue en produccion.

## Objetivo

Validar la viabilidad tecnica de un modelo basado en Deep Learning para mejorar la deteccion de fraude frente a un sistema tradicional basado en reglas, evaluando precision, errores de clasificacion, tiempo de inferencia y generalizacion sobre datos no vistos.

## Que incluye

- Generacion de dataset sintetico transaccional (12,000 registros).
- Esquema base de reglas para pre-test.
- Red neuronal MLP con dos capas ocultas para post-test.
- Metricas de clasificacion: accuracy, precision, recall, F1-score, tasas FP/FN y tiempo de inferencia.
- Matrices de confusion comparativas.
- Aplicacion interactiva en Streamlit para explorar resultados y probar transacciones simuladas.

## Resultados experimentales (conjunto de prueba)

| Metrica | Reglas base | Deep Learning MLP |
|---|---:|---:|
| Accuracy | 90.50% | **95.22%** |
| F1-score | 5.52% | **72.78%** |
| Error total | 9.50% | **4.78%** |
| Falsos positivos | 0.00% | 1.54% |
| Inferencia por transaccion | 0.0021 ms | **0.0004 ms** |

El esquema de reglas muestra alta exactitud aparente, pero un recall muy bajo (2.84%), lo que evidencia limitaciones ante fraude en escenarios desbalanceados. El modelo de Deep Learning mejora de forma consistente el equilibrio entre deteccion y error.

## Estructura del repositorio

```text
.
├── app.py                  # Demo interactiva con Streamlit
├── train.py                # Entrenamiento y evaluacion del prototipo
├── requirements.txt
├── src/
│   ├── synthetic_data.py   # Generacion de datos sinteticos y reglas base
│   ├── model.py            # MLP implementado con NumPy
│   └── metrics.py          # Metricas y matriz de confusion
├── data/                   # Dataset sintetico generado
└── artifacts/              # Modelo entrenado y metricas exportadas
```

## Requisitos

- Python 3.10+
- Dependencias en `requirements.txt`

## Instalacion y ejecucion

```powershell
python -m pip install -r requirements.txt
python train.py
streamlit run app.py
```

Despues de `train.py` se generan o actualizan:

- `data/transacciones_sinteticas.csv`
- `artifacts/modelo_mlp_numpy.pkl`
- `artifacts/metricas.json`
- `artifacts/resultados_resumen.md`

## Variables del dataset sintetico

- `monto`, `hora`, `confianza_dispositivo`, `antiguedad_cuenta_dias`
- `transacciones_ultima_hora`, `intentos_fallidos_24h`, `distancia_geo_km`
- `riesgo_comercio`, `nuevo_dispositivo`, `uso_vpn`, `operacion_extranjera`, `score_velocidad`

## Metodologia resumida

1. Generacion de transacciones sinteticas con tasa de fraude controlada (~10%).
2. Particion 70% entrenamiento / 15% validacion / 15% prueba.
3. Comparacion pre-test (reglas) vs post-test (Deep Learning).
4. Evaluacion con metricas orientadas a fraude y matriz de confusion.

## Limitaciones

- Los datos son sinteticos; la generalizacion a una fintech real requiere validacion con datos anonimizados y autorizacion institucional.
- El prototipo es una prueba de concepto academica, no un sistema antifraude operativo.

## Autor

**Kevin Anthony Cama Sanchez**  
Ingenieria de Sistemas — Ciencia de datos e Inteligencia Artificial

## Licencia

Uso academico y de portfolio. Consultar al autor antes de reutilizar el codigo en produccion.
