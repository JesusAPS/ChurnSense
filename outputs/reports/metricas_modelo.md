# 📈 Reporte de Métricas — ChurnSense

> Generado automáticamente por el pipeline de entrenamiento.  
> Última ejecución: **2026-04-15 12:31:39**

---

## Distribución de Clases

| Fase | Clase 0 (No Churn) | Clase 1 (Churn) |
|------|--------------------|-----------------|
| Antes de SMOTE | 3879 | 1402 |
| Después de SMOTE | 3879 | 3879 |

## Rendimiento del Modelo (25% Prueba)

| Métrica | Valor |
|---------|-------|
| Exactitud (Accuracy) | 0.7831 |
| Precisión (Precision) | 0.5899 |
| Recall | 0.5974 |
| F1-Score | 0.5936 |
| AUC-ROC | 0.8226 |

## Mejores Hiperparámetros

| Parámetro | Valor |
|-----------|-------|
| n_estimators | 200 |
| learning_rate | 0.1 |
| max_depth | 4 |
| subsample | 0.8 |

## Gráficos Generados

- `outputs/figures/curva_roc.png` — Curva ROC
- `outputs/figures/matriz_confusion.png` — Matriz de Confusión
- `outputs/figures/feature_importance.png` — Importancia de Variables (Top 12)
- `outputs/figures/eda_distribucion_churn.png` — Distribución de Abandono
- `outputs/figures/eda_correlacion_variables.png` — Correlación con Churn
