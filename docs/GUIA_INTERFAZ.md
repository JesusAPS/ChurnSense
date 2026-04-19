# ⚙️ Guía del Escriba: Panel de Control ChurnSense

Esta guía está imbuida con la sabiduría necesaria para que cualquier Escriba o Comisario pueda operar el Cogitador de predicción sin caer en la ignorancia tecnológica.

---

## 🏛️ Visión del Trono
El dashboard de ChurnSense, forjado en **Streamlit**, es el altar visual donde el Espíritu de la Máquina despierta para analizar la lealtad de la población. Permite introducir manualmente los datos de un ciudadano y evaluar su riesgo de Herejía (Abandono) en tiempo real.

Está dividido en cuatro sectores sagrados:
1. **Consola del Escriba (Panel Lateral)**
2. **Medidor de Escándalo de Herejía (Dashboard Principal)**
3. **Escrutinio de Inconsistencias (Validaciones)**
4. **Reliquias de Importancia (Métricas & Gráficos)**

---

## 🛠️ Operación de los Sectores

### 1. Panel Lateral: Escrutinio del Ciudadano
Ubicado a babor, este es el formulario donde ingresas los datos del sujeto.
Representa sus ciclos de servicio, sus tributos y sus conexiones técnicas.

*   **Ciclos de Servicio (Tenure):** Ajusta desde nuevos reclutas hasta siervos veteranos de muchos años.
*   **Diezmos (Monthly/Total Charges):** Tributos pagados en moneda del Imperio (USD).
*   **Campos de Conexión:** Aquí seleccionas si el sujeto usa Fibra Óptica o si tiene la bendición del Soporte Técnico.

> [!TIP]
> Cualquier ajuste en las palancas laterales **invocará de inmediato** el juicio del Espíritu de la Máquina.

### 2. Dashboard Principal: Juicio de Lealtad
El bloque central diseñado para mostrar el estado del sujeto ante un Comisario.

*   **Veredicto del Espíritu (Izquierda):** Aparecerá con el Sello de Pureza verde para `CLIENTE RETENIDO` o con la Alerta de Traición roja brillante para `RIESGO DE ABANDONO`.
*   **Probabilidad de Herejía (Velocímetro):** Refleja la seguridad del Cogitador en su propio escaneo. Un valor del 85% significa que el sujeto está a punto de jurar lealtad al Caos.

### 3. Escrutinio de Inconsistencias (Defensa contra el Caos)
Esta sección la agregué porque aprendí que los datos corruptos llevan a juicios erróneos. El Cogitador detecta si mientes en los datos y muestra advertencias naranjas:

*   **Servicio sin tributo:** Un siervo que lleva ciclos activo pero no ha pagado diezmos.
*   **Tecnología fantasma:** Declarar que el sujeto no tiene Internet pero que usa sistemas de Seguridad Sagrada (Online).

> [!NOTE]
> Las advertencias son informativas. El Cogitador emitirá su juicio, pero te avisará que los datos huelen a herejía técnica (inconsistencia).

### 4. Reliquias de Importancia y Verdad
En la base del altar, se muestran las razones lógicas del juicio:

*   **Variables Clave (Feature Importance):** El rastro que el Espíritu de la Máquina siguió para decidir. Nos dice cuáles son las "tentaciones" más comunes para la fuga.
*   **Curva ROC:** La prueba visual de que nuestro Espíritu de la Máquina es una réplica exacta de la justicia imperial y no una simple moneda al aire.

## 🚀 Despertar del Sistema
1. El rito del entrenamiento (`python churn_train.py`) debe haber sido completado para insuflar vida al Cogitador.
2. Abre la terminal imperial.
3. Activa el entorno virtual y entona: `streamlit run app.py`
