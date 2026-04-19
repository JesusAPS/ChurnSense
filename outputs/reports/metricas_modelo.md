# 📈 Reporte de Métricas — ChurnSense

> Generado automáticamente por el pipeline de entrenamiento.  
> Última ejecución: **2026-04-15 12:31:39**

---

## ⚖️ 1. Distribución de Clases (Balanceo con SMOTE)

| Fase | Clase 0 (No Churn) | Clase 1 (Churn) | Estado |
|------|--------------------|-----------------|--------|
| **Antes de SMOTE** | 3879 | 1402 | ⚠️ Desbalanceado |
| **Después de SMOTE** | 3879 | 3879 | ✅ Balanceado |

### 📝 Mi Interpretación del Balanceo:
*   **El Problema:** Antes de SMOTE, el 73.4% de los clientes no abandonaban y el 26.6% sí. Esto es un desbalance significativo que hace al **"modelo perezoso"**: tendería a predecir que nadie se va para obtener un buen puntaje sin aprender nada.
*   **La Solución:** Con SMOTE, duplicamos matemáticamente la clase minoritaria para que el modelo tenga el mismo número de ejemplos. Esto hace que cuando el modelo entrene, tenga más datos para aprender el comportamiento real de quienes abandonan y no se fije solo por cantidad.

---

## 🎯 2. Rendimiento del Modelo (25% Prueba)

| Métrica | Valor | Resumen Rápido |
|---------|-------|----------------|
| **Exactitud (Accuracy)** | 0.7831 | 78.31% de acierto general |
| **Precisión (Precision)** | 0.5899 | 59 de cada 100 alertas son ciertas |
| **Recall** | 0.5974 | Capturamos al 60% de los desertores |
| **F1-Score** | 0.5936 | Balance entre Precisión y Recall |
| **AUC-ROC** | 0.8226 | Capacidad de distinción (Excelente) |

### 🧠 Mis Conclusiones de las Métricas (Códice del Adeptus Data):
*   **Accuracy:** El Espíritu de la Máquina acierta el 78.31% de sus juicios, pero no es la verdad absoluta. En un universo lleno de datos corruptos (desbalanceados), guiarse solo por el Accuracy es como entrar en la Disformidad sin un Astrónomo.
*   **Precisión (La Puntería del Astartes):** De cada 100 objetivos que marcamos como "Herejes" (Fuga), acertamos en 59. Los otros 41 son ciudadanos leales marcados por error. **Osea, lo que yo entiendo:** No queremos desperdiciar recursos del Imperio ejecutando protocolos de retención en ciudadanos que en realidad están felices sirviendo en nuestra flota.
*   **Recall (El Escáner de la Inquisición):** De cada 100 herejes que realmente intentan desertar del Imperio, nuestro escáner logra detectar a 60. **Desde mi punto de vista:** Evitar que esos 60 se escapen es lo que mantiene la estabilidad de nuestro sector comercial.
*   **F1-Score (El Equilibrio del Mechanicus):** Es el balance sagrado. En la guerra, si tu Puntería (Precisión) es perfecta pero tu Escáner (Recall) es ciego, la batalla está perdida. **Osea:** Con un **0.59**, mantenemos un equilibrio saludable para no lanzar falsas acusaciones de herejía y, al mismo tiempo, no dejar que los desertores escapen de la justicia imperial.
*   **AUC-ROC (El Sello de Pureza):** Un 0.5 es ser un simple servidor lobotomizado. **Lo que entendí:** Un **0.82** significa que nuestro Cogitador tiene un "instinto bendecido" para distinguir perfectamente a los siervos leales de aquellos que ya han sido tentados por el Caos (el abandono).

---

## ⚙️ 3. Mejores Hiperparámetros (RandomizedSearchCV)

| Parámetro | Valor |
|-----------|-------|
| `n_estimators` | 200 |
| `learning_rate` | 0.1 |
| `max_depth` | 4 |
| `subsample` | 0.8 |

---

## 🖼️ 4. Gráficos Generados

*   `outputs/figures/curva_roc.png` — Curva ROC
*   `outputs/figures/matriz_confusion.png` — Matriz de Confusión
*   `outputs/figures/feature_importance.png` — Importancia de Variables (Top 12)
*   `outputs/figures/eda_distribucion_churn.png` — Distribución de Abandono
*   `outputs/figures/eda_correlacion_variables.png` — Correlación con Churn

---
*ChurnSense v2.0 · Proyecto Portfolio · Aprendizaje Continuo*
