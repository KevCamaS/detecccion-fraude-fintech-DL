# Detección de fraude en banca digital Fintech con Deep Learning

Prototipo académico con **datos sintéticos**. Compara un esquema de reglas frente a un modelo **Deep Learning MLP** (NumPy).

> Propuesta de investigación. No usa datos reales de clientes ni representa un sistema en producción.

## Demo local

```powershell
cd prototipo_fraude_dl
python -m pip install -r requirements.txt
python train.py
streamlit run app.py
```

1. Abre la pestaña **Demo**.
2. Pulsa **Cargar ejemplo legítima** → debe salir **LEGÍTIMA**.
3. Pulsa **Cargar ejemplo fraude** → debe salir **FRAUDE**.
4. Revisa **Resultados** (O₁ vs O₂).

## Publicar el link (recomendado)

Para esta app (Python + Streamlit) usa **Streamlit Community Cloud**, no Netlify.

1. Sube/actualiza el repo en GitHub.
2. Entra a https://share.streamlit.io
3. New app → selecciona el repo → archivo `app.py`
4. Main file path: `app.py` (o `prototipo_fraude_dl/app.py` según la raíz del repo)
5. Deploy → copia el link público y compártelo.

## Resultados (conjunto de prueba sintético)

| Métrica | Reglas | Deep Learning |
|---|---:|---:|
| Accuracy | 90.50% | 95.22% |
| F1-score | 5.52% | 72.78% |
| Recall | 2.84% | 65.34% |
| Error total | 9.50% | 4.78% |

## Autor

Kevin Anthony Cama Sánchez — UNDC
