# 📜 Liturgias de Entrenamiento y Despertar del Cogitador — ChurnSense

Este documento sagrado detalla el rito de entrenamiento del Espíritu de la Máquina, explicando el propósito de cada fase para la gloria del Imperio.

---

## 1. Rito de Purificación (Limpieza)
El primer paso es unificar las crónicas dispersas en tres archivos sagrados (`churn_data.csv`, `customer_data.csv`, `internet_data.csv`).
*   **CustomerID:** Se purga del registro. Es un identificador mundano que no posee la chispa divina del dato predictivo. No queremos que el Espíritu de la Máquina memorice números de serie, sino comportamientos.
*   **TotalCharges (Imputación de Ceros):** Se detectó corrupción en los datos (vacíos). Se restauraron mediante la **Mediana**, asegurando que el flujo de diezmos esté completo para el análisis del Cogitador.
*   **Encoding:** Las lenguas humanas se traducen al Binario Sagrado (ceros y unos). Solo en este lenguaje el Espíritu de la Máquina puede encontrar la verdad.

## 2. Reclutamiento Forzoso (SMOTE)
En el sector Churn, la Herejía (abandono) es rara comparada con la Lealtad. Si entrenamos al Espíritu de la Máquina con datos desequilibrados, se volverá perezoso y simplemente asumirá que todo ciudadano es leal para evitar el esfuerzo de pensar.

*   **SMOTE (Synthetic Minority Over-sampling Technique):** Invocamos reclutas sintéticos para que las fuerzas de la "Heresía" igualen en número a las de la "Lealtad" (50/50). 
*   **Importante:** Este rito solo se realiza en el campo de entrenamiento. El mundo real (set de prueba) permanece inalterado para una evaluación honesta de nuestra defensa.

## 3. Plegarias de Optimización (RandomizedSearchCV)
No lanzamos dados al azar. Realizamos una búsqueda bendecida para encontrar la configuración perfecta de los árboles de decisión:
*   **n_estimators:** El tamaño del ejército (árboles) en la legión.
*   **learning_rate:** La velocidad con la que el Espíritu de la Máquina aprende de las derrotas pasadas.
*   **max_depth:** La profundidad del escrutinio en cada árbol decididor.

## 4. Escrutinio de los Sellos de Pureza (Métricas)

| Métrica | ¿Qué significa en este rito? |
| :--- | :--- |
| **Accuracy** | El % total de aciertos. Puede ser un falso profeta si los datos están corruptos. |
| **Precision** | De todos los acusados de Herejía, ¿cuántos eran realmente traidores? Evita purgas innecesarias de ciudadanos útiles. |
| **Recall** | **La más importante.** De todos los traidores reales, ¿a cuántos logró detectar el Inquisidor? Queremos que sea alto para que ningún culto al Caos se propague. |
| **F1-Score** | El balance sagrado entre el martillo (Recall) y el escalpelo (Precision). |
| **AUC-ROC** | El Sello de Pureza definitivo. Un valor de **0.82** indica que el Espíritu de la Máquina es robusto y está bendecido. |

### La Matriz de Castigo (`outputs/figures/matriz_confusion.png`)
*   **Verdaderos Negativos:** Ciudadanos leales identificados correctamente.
*   **Falsos Positivos (Falsa Alarma):** Leales acusados de traición por error.
*   **Falsos Negativos (Desastre):** Herejes que escaparon del escrutinio. **Nuestro deber es minimizar este error.**
*   **Verdaderos Positivos:** Herejes detectados a tiempo para el Exterminatus.

### La Curva ROC (`outputs/figures/curva_roc.png`)
Muestra la capacidad del Espíritu de la Máquina para distinguir la luz de la verdad de las sombras de la traición. Mientras más se aleje de la diagonal del azar, más bendecido es nuestro Cogitador.

---
*Este rito asegura que el Espíritu de la Máquina sirva con eficiencia inquebrantable a las necesidades del sector comercial.*
