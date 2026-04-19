# 🖼️ Guía de Lectura de las Reliquias Visuales — ChurnSense

> *"Un gráfico sin interpretación es como una espada sin filo. Los datos hablan, pero hay que saber escucharlos."*

Este documento explica cómo leer e interpretar cada uno de los 5 gráficos que genera el pipeline de entrenamiento. La idea es que no solo veas colores y barras, sino que entiendas qué historia te está contando cada reliquia.

---

## 📊 Reliquia 1: Distribución de Abandono (Churn)
**Archivo:** `outputs/figures/eda_distribucion_churn.png`

### ¿Qué estoy viendo?
Un gráfico de barras con dos columnas:
*   **Barra izquierda (0 = No Churn):** 5173 ciudadanos leales.
*   **Barra derecha (1 = Churn):** ~1869 herejes que abandonaron el servicio.

### ¿Cómo lo leo?
La diferencia de altura entre las barras es **la razón por la que usamos SMOTE**. Osea, si le enseñas al Espíritu de la Máquina solo con estos datos crudos, verá que la inmensa mayoría son leales y se volverá "perezoso": simplemente predecirá "Leal" para todo el mundo y sacará un 73% de Accuracy sin haber aprendido nada.

### Lo que entendí:
Este gráfico me confirmó que **el desbalance es real y significativo**. No es un 60/40 donde podrías ignorarlo — es un 73/27 donde el modelo necesita ayuda (SMOTE) para tomar en serio a la clase minoritaria. Es como si en una galaxia de 7000 mundos, solo 1869 estuvieran bajo ataque del Caos. Parece poco, pero si los ignoras, la infección se propaga.

---

## 📊 Reliquia 2: Correlación de Variables con Churn
**Archivo:** `outputs/figures/eda_correlacion_variables.png`

### ¿Qué estoy viendo?
Un gráfico de barras horizontales que muestra la **correlación** de cada variable con el Churn. Las barras van de rojo (correlación negativa) a azul (correlación positiva).

### ¿Cómo lo leo?
*   **Barras azules (derecha) = Más Herejía:** Estas variables están asociadas con mayor probabilidad de abandono. Mientras más larga la barra azul, más peligrosa es esa característica.
*   **Barras rojas (izquierda) = Más Lealtad:** Estas variables protegen al ciudadano. Mientras más larga la barra roja, más blindado está el sujeto contra la fuga.

### Los hallazgos clave que encontré:

| Variable | Correlación | Lo que entendí |
|----------|-------------|----------------|
| **Internet: Fibra Óptica** | 🔵 +0.31 (la más alta) | Los clientes con fibra óptica son los más propensos a irse. Osea, pagan más y esperan más — si el servicio no cumple, se van rápido |
| **Pago: Cheque Electrónico** | 🔵 +0.30 | Este método de pago es una señal de alarma. Desde mi punto de vista, es un diezmo informal que no genera compromiso |
| **Cargo Mensual** | 🔵 +0.19 | A más caro el servicio, más riesgo. Lógico — si pagas mucho y no estás contento, buscas alternativas |
| **Meses (Antigüedad)** | 🔴 -0.35 (la más protectora) | La variable más poderosa de todas: mientras más tiempo llevas como cliente, menos te vas. Los veteranos son leales |
| **Contrato: 2 Años** | 🔴 -0.30 | Un juramento largo = lealtad garantizada. Tiene todo el sentido |

### Desde mi punto de vista:
Este gráfico es la "chuleta" más valiosa del proyecto. Si yo fuera el Adeptus Marketing, me fijaría en los clientes con Fibra Óptica + Cheque Electrónico + pocos meses de antigüedad. Ese es el perfil del hereje perfecto.

---

## 📊 Reliquia 3: Feature Importance (Top 12)
**Archivo:** `outputs/figures/feature_importance.png`

### ¿Qué estoy viendo?
Las 12 variables que el Espíritu de la Máquina (Gradient Boosting) determinó como **las más importantes para tomar su decisión**. A diferencia de la correlación, esto no mide relación lineal — mide cuánto usó el modelo cada variable para dividir sus árboles de decisión.

### ¿Cómo lo leo?
Las barras van ordenadas de mayor a menor importancia. La barra más larga es la variable que más le importó al modelo.

### Los hallazgos clave:

| # | Variable | Importancia | Lo que entendí |
|---|----------|-------------|----------------|
| 1 | **Pago: Cheque Electrónico** | 0.277 | El rey absoluto. El modelo dice: "si pagas con cheque electrónico, eres sospechoso". Osea, este método de pago sin compromiso es la señal más fuerte de fuga |
| 2 | **Meses (Antigüedad)** | 0.183 | La segunda más importante. Cuánto tiempo llevas es fundamental — los reclutas nuevos son los más vulnerables |
| 3 | **Cargos Totales** | 0.107 | El historial financiero total del ciudadano pesa mucho en el juicio |
| 4 | **Cargo Mensual** | 0.089 | Lo que pagas ahora mismo también importa |
| 5 | **Internet: Fibra Óptica** | 0.083 | La fibra óptica sigue apareciendo como factor de riesgo |

### Desde mi punto de vista:
Lo interesante es comparar esto con la Correlación (Reliquia 2). La correlación dice que "Fibra Óptica" es la #1, pero el Feature Importance dice que es "Cheque Electrónico". **¿Por qué la diferencia?** Porque la correlación mide relaciones simples (lineales), mientras que el Feature Importance mide las relaciones complejas que el modelo encontró combinando múltiples variables a la vez. Osea, el modelo descubrió algo que la correlación simple no veía.

---

## 📊 Reliquia 4: Matriz de Confusión
**Archivo:** `outputs/figures/matriz_confusion.png`

### ¿Qué estoy viendo?
Una tabla de 2×2 que compara lo que el modelo **predijo** (eje X) contra lo que **realmente pasó** (eje Y). Los números representan cantidad de ciudadanos.

### ¿Cómo lo leo?
Imagina que la matriz es un campo de batalla con 4 cuadrantes:

```
                    PREDICCIÓN DEL COGITADOR
                    ┌──────────────┬──────────────┐
                    │  Predijo:    │  Predijo:    │
                    │  "LEAL" ✅   │  "HEREJE" ⚠️ │
    ┌───────────────┼──────────────┼──────────────┤
    │ Era LEAL      │    1100      │     194      │
    │ en realidad   │  ✅ ACIERTO  │  ❌ Falsa    │
    │               │  (VN)        │  Alarma (FP) │
    ├───────────────┼──────────────┼──────────────┤
    │ Era HEREJE    │     188      │     279      │
    │ en realidad   │  ☠ ESCAPÓ   │  ✅ ACIERTO  │
    │               │  (FN)        │  (VP)        │
    └───────────────┴──────────────┴──────────────┘
```

### Los números reales del escrutinio:
*   **1100 (Verdaderos Negativos):** Ciudadanos leales que el modelo identificó correctamente como leales. **Perfecto.**
*   **194 (Falsos Positivos):** Ciudadanos leales que el modelo acusó de herejía por error. **Osea**, les lanzaríamos una oferta de retención innecesaria. Molesto, pero no grave.
*   **188 (Falsos Negativos) — ☠ EL PELIGRO:** Herejes reales que escaparon del escáner. El modelo los dejó pasar como "leales" y se fugaron. **Desde mi punto de vista**, este es el cuadrante que más me preocupa porque cada uno de esos 188 es un cliente perdido = dinero perdido.
*   **279 (Verdaderos Positivos):** Herejes detectados a tiempo. **El Cogitador cumplió su misión.**

### Lo que entendí:
El modelo es mejor detectando leales (1100 aciertos) que detectando herejes (279 aciertos). Eso tiene sentido porque la clase mayoritaria siempre es más fácil de aprender. Los 188 que se escaparon son nuestro talón de Aquiles — ahí es donde el Recall (59.74%) nos dice que todavía tenemos margen de mejora.

---

## 📊 Reliquia 5: Curva ROC (Sello de Pureza)
**Archivo:** `outputs/figures/curva_roc.png`

### ¿Qué estoy viendo?
Un gráfico con dos líneas:
*   **Línea azul (curva del modelo):** El rendimiento real de nuestro Cogitador.
*   **Línea gris punteada (diagonal):** Lo que haría un modelo al azar (tirar una moneda).
*   **Área sombreada azul:** Mientras más grande el área, mejor es el modelo.

### ¿Cómo lo leo?
*   **Eje X (Tasa de Falsos Positivos):** De izquierda a derecha, cuántos leales estamos acusando injustamente.
*   **Eje Y (Tasa de Verdaderos Positivos):** De abajo a arriba, cuántos herejes estamos atrapando correctamente.
*   **El objetivo ideal:** Que la curva azul se pegue a la **esquina superior izquierda** (muchos herejes atrapados con pocas falsas alarmas).

### Lo que entendí:
Nuestro modelo con **AUC = 0.8226** tiene una curva que se despega bien de la diagonal. Osea, no es un modelo que adivine al azar — realmente aprendió patrones. Si el AUC fuera 0.5, la curva azul se montaría encima de la línea punteada y sería como lanzar una moneda.

### Desde mi punto de vista:
Este gráfico es como el **Sello de Pureza** del modelo. Es la prueba definitiva que le muestras a un reclutador o a un gerente para decir: "Mira, mi IA no es un fraude. Tiene un talento real de 0.82 para separar al trigo de la paja." Un AUC por encima de 0.80 es considerado "bueno" en la industria, así que estamos en terreno sólido.

---

*"El conocimiento es poder. Protégelo bien." — Ave Imperator.* ⚙️💀
