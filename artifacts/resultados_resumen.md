# Resultados experimentales del prototipo

Dataset sintetico:
- Total de transacciones: 12000
- Entrenamiento: 8400
- Validacion: 1800
- Prueba: 1800
- Tasa de fraude sintetico: 10.13%

Comparacion principal:

| Metrica | Reglas base | Deep Learning MLP |
|---|---:|---:|
| Accuracy | 90.50% | 95.22% |
| Precision | 100.00% | 82.14% |
| Recall | 2.84% | 65.34% |
| F1-score | 5.52% | 72.78% |
| Tasa de falsos positivos | 0.00% | 1.54% |
| Tasa de falsos negativos | 97.16% | 34.66% |
| Error total | 9.50% | 4.78% |
| Inferencia por transaccion | 0.0018 ms | 0.0006 ms |

Conclusion experimental:
El prototipo simulado permite comparar un esquema tradicional basado en reglas frente a un modelo de Deep Learning entrenado con datos sinteticos. Los resultados sirven como validacion inicial de factibilidad tecnica, no como evidencia de despliegue real en una fintech.
