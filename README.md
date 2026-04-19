# ChurnSense 📡 — El Estandarte de la Lealtad

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/Machina--Learning-Adeptus-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Altar-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Imperium](https://img.shields.io/badge/Sector-Estable-21c964?style=flat-square)

**"Por el Dios Máquina, detectamos la Herejía antes de que florezca."**  
Motor de predicción de abandono de clientes (Churn) mediante **Gradient Boosting**, balanceo sintético de fuerzas (**SMOTE**) y un altar interactivo de visualización en **Streamlit**.

---

## 🏛️ Contexto y Misión Arcanus

La fuga de siervos (Churn) es un veneno para la economía del Imperio. Reclutar a un ciudadano nuevo cuesta diez veces más diezmos que mantener a uno leal bajo nuestro estandarte.

El objetivo de **ChurnSense** es que el Espíritu de la Máquina detecte a aquellos sujetos con alto riesgo de "Herejía Comercial" para que el Adeptus Marketing aplique ritos de retención proactivos.

## 📖 Diccionario de Traducción Imperial

> Para entender este proyecto, necesitas hablar el idioma del Imperio. Aquí traduzco cada concepto real del dataset de Kaggle a su equivalente en el Cuadragésimo Primer Milenio.

### El Escenario

| Concepto Real (Telecom) | Equivalente Imperial (W40K) |
|---|---|
| La empresa de telecomunicaciones | El **Imperium de la Humanidad** — provee servicios vitales a billones de ciudadanos |
| Los clientes (7042 registros) | Los **ciudadanos del sector** — siervos que dependen de los servicios imperiales |
| Servicio de Internet / Teléfono | Las **líneas de comunicación del Astropático** — sin ellas, los mundos quedan aislados |
| Fibra Óptica | La **Red del Astrónomo** — conexión de alta fidelidad entre sistemas |
| DSL (conexión básica) | **Transmisión Vox estándar** — lenta pero funcional |
| Soporte Técnico | Los **Tecnosacerdotes del Adeptus Mechanicus** |
| Streaming TV / Películas | **Propaganda Imperial y Entretenimiento** — mantiene la moral |

### La Herejía (Churn)

| Acción del Cliente | Traducción Imperial |
|---|---|
| Cancelar el servicio (Churn = Yes) | **Herejía Comercial** — el ciudadano deserta y busca refugio en la competencia (el Caos) |
| Mantenerse activo (Churn = No) | **Lealtad Confirmada** — el siervo continúa sirviendo bajo el estandarte |
| Contrato mes a mes | **Mercenario sin juramento** — sin compromiso, puede desertar en cualquier momento |
| Contrato de 1-2 años | **Juramento de Servicio** — atado al Imperio por honor |
| Pago con cheque electrónico | **Diezmo informal** — método asociado a mayor riesgo de fuga (dato real del modelo) |

### El Cogitador (La IA)

| Proceso de Data Science | Rito Imperial |
|---|---|
| Limpiar datos | **Rito de Purificación** — eliminar la corrupción de los registros |
| Entrenar el modelo | **Despertar al Espíritu de la Máquina** |
| SMOTE (balanceo) | **Reclutamiento Forzoso** — crear reclutas sintéticos para equilibrar fuerzas |
| RandomizedSearchCV | **Plegarias de Optimización** — buscar la configuración sagrada |
| Archivos `.pkl` | **Reliquias del Mechanicus** — artefactos que preservan el conocimiento |
| Dashboard Streamlit | **El Altar de Escrutinio** — donde el Inquisidor consulta al Cogitador |

> 📜 Para el lore completo, consulta [`docs/LORE_CHURNSENSE.md`](docs/LORE_CHURNSENSE.md)

---

## 📜 Registros de Rendimiento (Escrutinio del Cogitador)

| Métrica | Valor Sagrado |
|---------|---------------|
| Exactitud (Accuracy) | 0.7831 |
| Precisión (Precision) | 0.5899 |
| **Recall (Detección de Herejes)** | **0.5974** |
| F1-Score | 0.5936 |
| **AUC-ROC (Sello de Pureza)** | **0.8226** |

> El **Recall** y el **AUC-ROC** son nuestras reliquias más valiosas. Necesitamos asegurar que ningún hereje escape del sector (Recall) y confirmar que nuestro Cogitador sabe distinguir la luz de la verdad de las mentiras del Caos (AUC-ROC).

## 🛠️ Los Pasos del Adeptus Mechanicus

El proyecto sigue los ritos sagrados de la Ciencia de Datos Imperial:

1. **Recopilación de Crónicas:** Unificamos los registros de demografía, contratos y servicios en un solo flujo sagrado de datos.
2. **Purificación de Registros:** Corregimos nulos y corrupción de datos en el campo `TotalCharges` mediante medicina estadística.
3. **Escritura del Binario Sagrado:** Transformamos lenguas humanas en números (One-Hot Encoding) para que la máquina entienda.
4. **Despertar del Espíritu (Entrenamiento):**
    *   **SMOTE (Equilibrio de Fuerzas):** Reclutamos ejemplos sintéticos para que la Herejía no sea ignorada por falta de volumen.
    *   **Plegarias de Optimización:** Buscamos los hiperparámetros ganadores mediante rituales de validación cruzada.
5. **Escrutinio Final:** Evaluamos al Espíritu de la Máquina en un campo de batalla desconocido (25% de datos aislados).

---

## 🖼️ Reliquias Visuales

### El Sello de Pureza (Curva ROC)
Muestra la capacidad del modelo para distinguir la lealtad de la traición.  
![Curva ROC](outputs/figures/curva_roc.png)

### El Mapa del Castigo (Matriz de Confusión)
Visualización de los aciertos y errores cometidos por el Inquisidor.  
![Matriz de Confusión](outputs/figures/matriz_confusion.png)

### Las Tentaciones Dominantes (Feature Importance)
Variables que más influyen en la caída de un ciudadano hacia el abandono.  
![Feature Importance](outputs/figures/feature_importance.png)

---

## 💻 Jerarquía de Archivos

```
ChurnSense/
├── data/                            # Crónicas originales de la población
├── models/                          # Espíritus de la Máquina compilados (.pkl)
├── outputs/
│   ├── figures/                     # Reliquias visuales del escrutinio
│   └── reports/
│       ├── metricas_modelo.md       # Códice automático de rendimiento
│       └── training.log
├── docs/
│   ├── EXPLICACION_ENTRENAMIENTO.md # Liturgia profunda del rito
│   ├── GUIA_INTERFAZ.md             # Guía para el Escriba operador
│   ├── GUIA_RELIQUIAS_VISUALES.md   # Cómo leer cada gráfico generado
│   └── LORE_CHURNSENSE.md           # Códice Lore: la traducción imperial
├── churn_train.py                   # El rito de creación y entrenamiento
├── churn_predict.py                 # Oráculo de consulta rápida
├── app.py                           # El Altar de Streamlit (Interfaz)
└── requirements.txt
```

---

## 🚀 Despertar del Sistema

```bash
# 1. Preparar el Habitáculo venv
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 2. Insuflar vida al Espíritu de la Máquina
python churn_train.py

# 3. Consultar el Oráculo en el Altar
streamlit run app.py
```

---

*ChurnSense v2.0 · Al servicio del Dios Máquina y el Imperio de los Datos.*
