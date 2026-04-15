# ChurnSense 📡

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Estado-Completo-21c964?style=flat-square)

Motor de predicción de abandono de clientes (Churn) con **Gradient Boosting**, balanceo sintético (**SMOTE**) y dashboard interactivo en **Streamlit**.

---

## 📌 Contexto y Objetivo

El abandono de clientes es uno de los problemas más costosos para cualquier empresa de servicios. Adquirir un cliente nuevo es, estadísticamente, mucho más costoso que retener a uno existente.

El objetivo de ChurnSense es **identificar usuarios con alto riesgo de cancelar** sus servicios antes de que lo hagan, permitiendo al equipo de marketing y atención al cliente aplicar estrategias de retención proactivas.

## 📊 Resultados del Modelo

| Métrica | Valor |
|---------|-------|
| Exactitud (Accuracy) | 0.7831 |
| Precisión (Precision) | 0.5899 |
| **Recall** | **0.5974** |
| F1-Score | 0.5936 |
| **AUC-ROC** | **0.8226** |

> El **Recall** y el **AUC-ROC** son las métricas más importantes para este caso de uso. Necesitamos detectar la mayor cantidad de clientes en riesgo (Recall), y el AUC-ROC nos confirma que el modelo tiene una buena capacidad para distinguir entre los que se van y los que se quedan.

## 🗂️ Abordaje del Problema

El proyecto fue estructurado siguiendo de cerca el ciclo de vida clásico de la ciencia de datos:

### 1. Recopilación de Datos
El trabajo inició consolidando la información de los usuarios. Estos datos públicos provienen del dataset original [Telecom Customer Churn Prediction en Kaggle](https://www.kaggle.com/datasets/dileep070/logisticregression-telecomcustomer-churmprediction) y fueron divididos en tres orígenes distintos para este ecosistema:
* `customer_data.csv`: Información demográfica (edad, dependientes, pareja).
* `internet_data.csv`: Detalles sobre los servicios web contratados (fibra óptica, streaming, soporte).
* `churn_data.csv`: Datos del contrato, facturación y la etiqueta histórica (si el cliente abandonó o no).

Se fusionaron estos archivos utilizando el `customerID` como clave primaria para obtener un set de datos robusto de más de 7000 instancias.

### 2. Limpieza y Preparación (Data Wrangling)
Al revisar la calidad de los datos, tomamos decisiones importantes para garantizar que el modelo no se "confundiera":
* **Tratamiento de Nulos Ocultos:** Descubrimos que campos numéricos como `TotalCharges` venían como espacios en blanco en lugar de nulos lógicos. Solucionamos esto forzando un formato numérico y rellenando los *NaN* resultantes empleando la mediana estadística.
* **Limpieza de Ruido:** Descartamos la columna `customerID` antes de modelar para evitar un sobreajuste sin sentido (*overfitting*).
* **Transformación (One-Hot Encoding):** El algoritmo necesita números, no palabras. Transformamos nuestro "Yes/No" final a "1/0" y aplicamos "variables dummie" al resto de columnas de texto (categóricas).

### 3. Análisis Exploratorio (EDA)
Realizamos cruces de datos usando `seaborn` y `matplotlib` para descubrir correlaciones reales:
1. Graficamos la variable objetivo para notar el desbalance de clases típico en retención.
2. Comparamos todas las características transformadas contra el Churn para ver cuáles impactaban más estadísticamente (por ejemplo, clientes mes a mes, contratos largos).

### 4. Modelado y Entrenamiento
Decidí aislar la lógica en dos archivos para mantener la arquitectura escalable y "Production-Ready" (lista para producción). El pipeline de entrenamiento incluye tres mejoras de nivel profesional:

* **SMOTE (Balanceo Sintético):** El dataset de Churn es inherentemente desbalanceado (hay menos desertores). Usé SMOTE (*Synthetic Minority Over-sampling Technique*) **exclusivamente sobre los datos de entrenamiento** para generar muestras sintéticas que equilibren las clases y eviten que el modelo ignore la categoría que más importa, sin contaminar el set de prueba.
* **RandomizedSearchCV:** En lugar de establecer hiperparámetros de forma manual (`max_depth=3`), el script prueba automáticamente combinaciones de `n_estimators`, `learning_rate`, `max_depth` y `subsample` usando validación cruzada de 5 pliegues, seleccionando el ganador por AUC-ROC.
* **Feature Importance:** Una vez entrenado el modelo, generamos un gráfico (`outputs/figures/feature_importance.png`) con las 12 variables que el algoritmo determinó más críticas para explicar la fuga de clientes.

Finalmente se exporta todo a archivos `.pkl` guardados en la carpeta `models/` para usarlos sin necesidad de reentrenar.

### 5. Evaluación
Verificamos el éxito enfrentando nuestro modelo contra el 25% escondido. Generamos las métricas claves del negocio enfocándonos no solo en el Accuracy genérico, sino especialmente en el **Recall** (poder capturar realmente a los fugitivos). La Matriz de Confusión y la **Curva ROC** son exportadas como imagen para documentar visualmente el rendimiento del modelo.

---

## 🖼️ Capturas del Proyecto

### Curva ROC
![Curva ROC](outputs/figures/curva_roc.png)

### Matriz de Confusión
![Matriz de Confusión](outputs/figures/matriz_confusion.png)

### Feature Importance (Top 12)
![Feature Importance](outputs/figures/feature_importance.png)

### Distribución de Churn
![Distribución de Churn](outputs/figures/eda_distribucion_churn.png)

---

## 💻 Estructura del Proyecto

```
ChurnSense/
├── data/
│   ├── churn_data.csv
│   ├── customer_data.csv
│   └── internet_data.csv
├── models/                          # Generados por churn_train.py
│   ├── gb_model.pkl
│   ├── scaler.pkl
│   └── model_columns.pkl
├── outputs/
│   ├── figures/
│   │   ├── curva_roc.png
│   │   ├── matriz_confusion.png
│   │   ├── feature_importance.png
│   │   ├── eda_distribucion_churn.png
│   │   └── eda_correlacion_variables.png
│   └── reports/
│       ├── metricas_modelo.md       # Reporte automático de métricas
│       └── training.log
├── docs/
│   ├── EXPLICACION_ENTRENAMIENTO.md
│   └── GUIA_INTERFAZ.md
├── churn_train.py                   # Pipeline completo de entrenamiento
├── churn_predict.py                 # Inferencia rápida por consola
├── app.py                           # Dashboard interactivo (Streamlit)
├── requirements.txt
└── .gitignore
```

---

## 🚀 Cómo Ejecutarlo

```bash
# 1. Crear entorno virtual e instalar dependencias
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. Entrenar el modelo (genera los .pkl, gráficos y reporte de métricas)
python churn_train.py

# 3a. Hacer una predicción rápida por consola
python churn_predict.py

# 3b. Lanzar el dashboard web interactivo
streamlit run app.py
```

---

## 🛠️ Stack Tecnológico

| Categoría | Tecnología |
|-----------|------------|
| Lenguaje | Python 3.10+ |
| ML/Datos | scikit-learn, pandas, numpy, imbalanced-learn (SMOTE) |
| Visualización | matplotlib, seaborn |
| Dashboard | Streamlit |
| Persistencia | joblib (.pkl) |

---

*ChurnSense · Proyecto Portfolio · Dataset: [Kaggle](https://www.kaggle.com/datasets/dileep070/logisticregression-telecomcustomer-churmprediction)*
