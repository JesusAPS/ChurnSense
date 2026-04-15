# 📊 Registro y Explicación del Entrenamiento — ChurnSense

Este documento detalla el pipeline de entrenamiento del modelo de predicción de abandono, explicando el propósito de cada fase y cómo interpretar los resultados obtenidos.

---

## 1. Fase de Preparación y Limpieza
El primer paso es unificar la información dispersa en tres fuentes (`churn_data.csv`, `customer_data.csv`, `internet_data.csv`).
*   **CustomerID:** Se elimina después de la unión, ya que es un identificador aleatorio que no tiene peso predictivo (evitamos que el modelo memorice IDs).
*   **TotalCharges:** Se detectó que contenía espacios en blanco. Se forzó su conversión a numérico y se imputaron los nulos con la **mediana**, asegurando que el modelo tenga datos financieros completos.
*   **Encoding:** Las variables de texto se transforman en "columnas dummie" (ceros y unos). El modelo solo entiende lenguaje matemático.

## 2. Balanceo de Clases (SMOTE)
Uno de los mayores retos en Churn es el **desbalance**. Normalmente, la gran mayoría de los clientes *no* abandonan (clase 0). Si el modelo entrena con datos desbalanceados, se "volvería perezoso" y simplemente adivinaría que nadie se va para obtener un buen puntaje, fallando en detectar los casos críticos.

*   **SMOTE (Synthetic Minority Over-sampling Technique):** Creamos ejemplos sintéticos de clientes que sí abandonaron para que el algoritmo tenga el mismo número de ejemplos de ambas clases (50/50).
*   **Importante:** Solo aplicamos SMOTE en los datos de **entrenamiento**. El set de prueba se mantiene real para una evaluación honesta.

## 3. Optimización (RandomizedSearchCV)
No usamos valores al azar para configurar el Gradient Boosting. Ejecutamos una búsqueda automática para encontrar la mejor combinación de:
*   **n_estimators:** Número de árboles en el ensamble.
*   **learning_rate:** Qué tan rápido aprende de los errores previos.
*   **max_depth:** La profundidad (complejidad) de cada árbol.
*   **subsample:** El porcentaje de datos usados para cada árbol individual.

## 4. Interpretación de Resultados y Métricas

| Métrica | ¿Qué significa en este proyecto? |
| :--- | :--- |
| **Accuracy (Exactitud)** | El % total de aciertos. Puede ser engañoso si hay desbalance extremo. |
| **Precision** | De todos los que dijimos que "se van", ¿cuántos realmente se fueron? Evita molestar a clientes leales con ofertas innecesarias. |
| **Recall** | **La más importante.** De todos los que *realmente* se fueron, ¿a cuántos logramos detectar? Queremos que sea alto para no perder clientes por falta de detección. |
| **F1-Score** | Un promedio balanceado entre Precisión y Recall. |
| **AUC-ROC** | Mide la capacidad del modelo para distinguir entre "se queda" y "se va". Un valor de **0.82** indica que el modelo es muy robusto. |

### La Matriz de Confusión (`outputs/figures/matriz_confusion.png`)
*   **Verdaderos Negativos:** Clientes que se quedaron y el modelo acertó.
*   **Falsos Positivos (Falsa Alarma):** Clientes que se quedan, pero el modelo cree que se van.
*   **Falsos Negativos (Grave):** Clientes que se van, pero el modelo cree que se quedan. **Nuestra meta es minimizar este cuadrante.**
*   **Verdaderos Positivos:** Clientes detectados a tiempo antes de que se fugarán.

### La Curva ROC (`outputs/figures/curva_roc.png`)
La curva ROC la agregué después de revisar el proyecto y darme cuenta de que es uno de los gráficos más valorados cuando presentas un modelo de clasificación. Muestra la relación entre la **Tasa de Verdaderos Positivos** (cuántos clientes en riesgo capturo bien) y la **Tasa de Falsos Positivos** (cuántos clientes estables marco erróneamente como en riesgo), a lo largo de todos los posibles umbrales de decisión.

La línea diagonal punteada representa lo que haría un modelo al azar (tirar una moneda). Mientras más se aleje la curva azul de esa diagonal y más se acerque a la esquina superior izquierda, más poderoso es el modelo. El **área bajo la curva** (AUC) resume eso en un solo número — nuestro 0.82 confirma que el modelo aprendió patrones reales y no está adivinando.

## 5. Importancia de Variables (`outputs/figures/feature_importance.png`)
Este gráfico nos da la "lógica" detrás de la IA. Nos dice qué características pesaron más para la predicción final. Por ejemplo, si los "Cargos Mensuales" o el "Tipo de Contrato" aparecen arriba, marketing sabe exactamente qué palancas mover para retener al cliente.

## 6. Reporte Automático de Métricas (`outputs/reports/metricas_modelo.md`)
Este fue otro aprendizaje que tuve al revisar el proyecto: antes las métricas solo vivían dentro del log de entrenamiento, mezcladas con timestamps y mensajes de debug. Ahora el pipeline genera un archivo Markdown limpio y estructurado que se puede leer directamente en GitHub sin abrir la consola. Cada vez que reentrenamos, el reporte se actualiza automáticamente con la fecha, los hiperparámetros ganadores y las métricas finales.

---
*Este reporte se genera para asegurar la transparencia del modelo ante los stakeholders e ingenieros del proyecto.*
