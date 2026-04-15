# 💻 Guía de Usuario: Dashboard Interactivo ChurnSense

Esta guía está diseñada para que cualquier persona técnica o de negocio pueda utilizar e interpretar correctamente el panel virtual (Dashboard) sin requerir conocimientos de código.

---

## 🌎 Visión General

El dashboard de ChurnSense, desarrollado en **Streamlit**, es la interfaz visual donde el modelo predictivo de Inteligencia Artificial (entrenado previamente) cobra vida. Permite ingresar manualmente el perfil de un cliente y evaluar su riesgo exacto de abandono en tiempo real.

Está dividido en cuatro zonas principales:
1. **Panel Lateral (Configuración del Perfil)**
2. **Zona de Medición de Riesgo (Dashboard Principal)**
3. **Validación Inteligente de Datos**
4. **Métricas de Perfil & Explicabilidad**

---

## 🛠️ Desglose de Zonas 

### 1. Panel Lateral: Parámetros del Cliente
Ubicado a la izquierda, este es el formulario donde ingresas los datos del usuario a evaluar. 
Representa las características demográficas, financieras y técnicas.

*   **Meses como cliente (Slider):** Ajusta desde el primer mes (nuevo usuario) hasta cuentas con muchísima antigüedad.
*   **Cargos Mensuales y Totales:** Facturación del cliente en USD.
*   **Campos Demográficos:** Preguntas básicas como "¿Es adulto mayor?", "¿Tiene dependientes?".
*   **Campos de Servicios Contratados:** Aquí seleccionas el tipo y volumen de servicios integrados que tiene el cliente. Por ejemplo, usuarios con *Fibra Óptica* pero sin *Soporte Técnico* suelen tener mayor fuga.

> [!TIP]
> Cualquier cambio que hagas en los menús desplegables o números del panel lateral **actualizará de inmediato** los resultados del reloj de riesgo, en menos de un segundo.

### 2. Dashboard Principal: Zona de Predicción
Es el bloque central visual diseñado para mostrarse a un gerente.

*   **Resultado de la Predicción (A la izquierda):** Te mostrará en color vivo el veredicto final. Verde para `CLIENTE RETENIDO` y un diseño rojo brillante (Risk Card) alertando sobre un posible `RIESGO DE ABANDONO`.
*   **Probabilidad de Abandono (El Velocímetro a la derecha):** Refleja la seguridad matemática de la IA sobre su propia predicción. 
    * *Ejemplo:* Si marca `85.2%`, está extremadamente seguro de que el cliente cancelará su servicio inminentemente. Si marca `49.5%`, es un perfil altamente riesgoso pero que el modelo aún clasifica como "estable" por un mínimo margen matemático. La barra reaccionará dinámicamente pintándose de rojo si supera el 50%.

### 3. Validación Inteligente de Datos
Esta es una sección que agregué porque me di cuenta de que en un producto real, si los datos del cliente no tienen lógica entre sí, la predicción tampoco la tendrá. El sistema ahora detecta inconsistencias automáticas y muestra advertencias naranjas sin bloquear la predicción:

*   **Tenure > 0 pero TotalCharges = 0:** Un cliente que lleva meses activo no puede tener cargos totales en cero.
*   **Sin internet + servicios activos:** Si seleccionas "Sin servicio de internet" pero dejas activos Streaming TV o Seguridad Online, el sistema te avisa.
*   **Cargo total menor que el mensual:** Si un cliente paga $70 al mes pero su acumulado total dice $50, algo no cuadra.

> [!NOTE]
> Las advertencias son informativas — no bloquean la predicción. La idea es que el usuario revise sus datos antes de tomar decisiones basadas en el resultado.

### 4. Explicabilidad y Base Científica
Ubicado en la parte inferior del documento, proporciona transparencia:

*   **Resumen Rápido:** Una tabla resumida confirmando los 4 puntos financieros/básicos que introdujiste arriba (Meses Activo, Cargo, Tipo de Contrato, Internet).
*   **Variables Clave (Feature Importance):** Presenta el gráfico estático generado durante el entrenamiento. Funciona como una "chuleta" o guía táctica: le recuerda al usuario cuáles son típicamente los valores a los que necesita ponerle más atención en el slider (Ej: El tipo de pago *Cheque electrónico* es vital en la toma de decisión para todos los perfiles).
*   **Curva ROC:** Muestra visualmente la capacidad discriminativa del modelo — qué tan bien separa a los clientes que se van de los que se quedan. Este gráfico lo agregué como mejora al pipeline de entrenamiento porque es uno de los más valorados en entrevistas técnicas y presentaciones de portafolio.

## 🚀 ¿Cómo Lanzarlo?
1. Debes haber ejecutado el entrenamiento (`python churn_train.py`) al menos una vez para generar los archivos compilados del modelo cerebral.
2. Abre tu terminal.
3. Activa tu entorno virtual y ejecuta:  `streamlit run app.py`
4. Automáticamente se abrirá en tu navegador web la dirección local del producto.
