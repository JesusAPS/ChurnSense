import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, ConfusionMatrixDisplay)
from imblearn.over_sampling import SMOTE
import joblib
import logging
import datetime
import os

# Asegurar que existan las carpetas de salida
os.makedirs("models", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

# Diccionario de traducción de campos para las gráficas
NOMBRES_ESPANOL = {
    'tenure': 'Meses (Antigüedad)',
    'TotalCharges': 'Cargos Totales',
    'MonthlyCharges': 'Cargo Mensual',
    'InternetService_Fiber optic': 'Internet: Fibra Óptica',
    'PaymentMethod_Electronic check': 'Pago: Cheque Electrónico',
    'PaperlessBilling_Yes': 'Facturación Digital: Sí',
    'PaymentMethod_Credit card (automatic)': 'Pago: Tarjeta de Crédito',
    'MultipleLines_Yes': 'Líneas Múltiples: Sí',
    'StreamingMovies_Yes': 'Streaming Películas: Sí',
    'Contract_Two year': 'Contrato: 2 Años',
    'gender_Male': 'Género: Masculino',
    'PaymentMethod_Mailed check': 'Pago: Cheque por Correo',
    'TechSupport_Yes': 'Soporte Técnico: Sí',
    'OnlineSecurity_Yes': 'Seguridad Online: Sí',
    'Contract_One year': 'Contrato: 1 Año',
    'Partner_Yes': 'Tiene Pareja: Sí',
    'Dependents_Yes': 'Tiene Dependientes: Sí',
    'SeniorCitizen': 'Adulto Mayor: Sí',
    'StreamingTV_Yes': 'Streaming TV: Sí',
    'OnlineBackup_Yes': 'Respaldo Online: Sí',
    'DeviceProtection_Yes': 'Protección Disp.: Sí',
    'MultipleLines_No phone service': 'Sin Serv. Telefónico',
    'PhoneService_Yes': 'Teléfono: Sí'
}

# Configuración de Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("outputs/reports/training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 1. CARGA Y UNION DE DATOS
# ──────────────────────────────────────────────
def load_and_merge_data():
    """Carga y unifica los 3 CSVs usando customerID como clave primaria."""
    logger.info("[1] Recopilando crónicas sagradas...")
    df_churn    = pd.read_csv('data/churn_data.csv')
    df_customer = pd.read_csv('data/customer_data.csv')
    df_internet = pd.read_csv('data/internet_data.csv')

    df = pd.merge(df_customer, df_churn, on='customerID')
    df = pd.merge(df, df_internet, on='customerID')
    logger.info(f"    Dataset unificado: {df.shape[0]} filas x {df.shape[1]} columnas")
    return df


# ──────────────────────────────────────────────
# 2. LIMPIEZA Y PREPARACION
# ──────────────────────────────────────────────
def clean_and_prepare_data(df):
    """Limpieza estructurada: nulos ocultos, encoding, separacion del target."""
    logger.info("[2] Iniciando rito de purificación y codificación binaria...")

    # TotalCharges viene con espacios en blanco en lugar de NaN
    # Usar asignación directa (no inplace) para compatibilidad con Pandas 3.x (Copy-on-Write)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    df.drop_duplicates(inplace=True)
    df.drop('customerID', axis=1, inplace=True)

    # Variable objetivo a binario
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # One-Hot Encoding — usar exclude para evitar warning de Pandas 3.x con 'object'
    categorical_cols = df.select_dtypes(exclude=['number', 'bool']).columns
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    return df_encoded


# ──────────────────────────────────────────────
# 3. EDA  (graficas exportadas)
# ──────────────────────────────────────────────
def run_eda(df_raw, df_encoded):
    """Genera y exporta graficos exploratorios."""
    logger.info("[3] Forjando reliquias visuales (EDA)...")
    sns.set_theme(style="whitegrid")

    # 3a. Distribucion de Churn — hue explícito para Seaborn ≥ 0.14
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df_raw, x='Churn', hue='Churn', palette='viridis', legend=False)
    ax.bar_label(ax.containers[0], fontsize=11)
    plt.title('Distribución de Abandono (Churn)', fontsize=14, fontweight='bold')
    plt.xlabel('Abandono'); plt.ylabel('Clientes')
    plt.tight_layout()
    plt.savefig('outputs/figures/eda_distribucion_churn.png', dpi=150)
    plt.close()

    # 3b. Correlacion de variables con Churn
    plt.figure(figsize=(10, 9))
    correlation = df_encoded.corr()['Churn'].sort_values(ascending=False).drop('Churn')
    nombres_traducidos = [NOMBRES_ESPANOL.get(col, col) for col in correlation.index]
    corr_df = pd.DataFrame({'feature': nombres_traducidos, 'value': correlation.values})
    sns.barplot(data=corr_df, x='value', y='feature', hue='feature', palette='coolwarm', legend=False)
    plt.title('Correlación de Variables Predictoras con Churn', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/figures/eda_correlacion_variables.png', dpi=150)
    plt.close()


# ──────────────────────────────────────────────
# 4. ENTRENAMIENTO CON SMOTE + GridSearch
# ──────────────────────────────────────────────
def train_model(df_encoded):
    """
    Pipeline completo de entrenamiento:
      - Split 75/25 estratificado
      - SMOTE sobre el conjunto de entrenamiento (evita data leakage)
      - StandardScaler
      - RandomizedSearchCV para hallar los mejores hiperparámetros
    """
    logger.info("[4] Despertando al Espíritu de la Máquina (Entrenamiento)...")

    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']

    # --- Split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    logger.info(f"    Distribución train antes de SMOTE: {y_train.value_counts().to_dict()}")

    # --- Mejora 1: SMOTE (solo sobre entrenamiento!) ---
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    logger.info(f"    Distribución train después de SMOTE: {pd.Series(y_train_res).value_counts().to_dict()}")

    # --- Escalado ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled  = scaler.transform(X_test)

    # --- Mejora 3: Búsqueda de Hiperparámetros ---
    logger.info("    Buscando hiperparámetros óptimos (RandomizedSearchCV)...")
    param_dist = {
        'n_estimators':  [100, 150, 200],
        'learning_rate': [0.05, 0.1, 0.15],
        'max_depth':     [2, 3, 4],
        'subsample':     [0.8, 1.0],
    }
    base_model = GradientBoostingClassifier(random_state=42)
    search = RandomizedSearchCV(
        base_model, param_dist,
        n_iter=20, cv=5, scoring='roc_auc',
        n_jobs=-1, random_state=42, verbose=0
    )
    search.fit(X_train_scaled, y_train_res)
    best_model = search.best_estimator_
    logger.info(f"    Mejores hiperparámetros encontrados: {search.best_params_}")

    return best_model, scaler, X_test_scaled, y_test, list(X.columns)


# ──────────────────────────────────────────────
# 5. EVALUACION
# ──────────────────────────────────────────────
def evaluate_model(model, X_test_scaled, y_test):
    """
    Calcula métricas, exporta la Matriz de Confusión y la Curva ROC.
    Retorna un diccionario con todas las métricas para que otros módulos puedan usarlo
    (como el reporte automático). Aprendí que es mejor retornar datos en vez de solo
    imprimirlos — así puedo reutilizarlos sin tener que parsear logs.
    """
    logger.info("\n[5] Escrutinio final del modelo (Prueba en campo de batalla):")

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    # Recopilar métricas en un diccionario reutilizable
    metrics = {
        'accuracy':  accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall':    recall_score(y_test, y_pred),
        'f1':        f1_score(y_test, y_pred),
        'auc_roc':   roc_auc_score(y_test, y_prob),
    }

    metrics_str = (
        f"\n    " + "-" * 41 +
        f"\n    Exactitud  (Accuracy):  {metrics['accuracy']:.4f}" +
        f"\n    Precisión  (Precision): {metrics['precision']:.4f}" +
        f"\n    Recall:                 {metrics['recall']:.4f}" +
        f"\n    F1-Score:               {metrics['f1']:.4f}" +
        f"\n    AUC-ROC:                {metrics['auc_roc']:.4f}" +
        f"\n    " + "-" * 41
    )
    logger.info(metrics_str)

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Churn', 'Churn'])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title('Matriz de Confusión', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/figures/matriz_confusion.png', dpi=150)
    plt.close()

    # Curva ROC — este gráfico no lo tenía antes y es de los más reconocidos
    # en Data Science. Básicamente muestra qué tan bien el modelo distingue
    # entre clientes que se van y los que se quedan, a lo largo de todos los
    # posibles umbrales de decisión.
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='#4361ee', linewidth=2.5, label=f'Modelo GB (AUC = {metrics["auc_roc"]:.4f})')
    plt.plot([0, 1], [0, 1], color='#888888', linestyle='--', linewidth=1, label='Azar (AUC = 0.5)')
    plt.fill_between(fpr, tpr, alpha=0.15, color='#4361ee')
    plt.xlabel('Tasa de Falsos Positivos (FPR)', fontsize=11)
    plt.ylabel('Tasa de Verdaderos Positivos (TPR)', fontsize=11)
    plt.title('Curva ROC — Capacidad Discriminativa del Modelo', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/figures/curva_roc.png', dpi=150)
    plt.close()
    logger.info("    Curva ROC exportada --> outputs/figures/curva_roc.png")

    return metrics, y_prob


# ──────────────────────────────────────────────
# 6. MEJORA 2: FEATURE IMPORTANCE
# ──────────────────────────────────────────────
def plot_feature_importance(model, feature_names, top_n=12):
    """Exporta un grafico con las N variables más importantes para el modelo."""
    logger.info(f"[6] Grabando el Códice de Tentaciones (Feature Importance, top {top_n})...")

    nombres_traducidos = [NOMBRES_ESPANOL.get(col, col) for col in feature_names]
    importances = model.feature_importances_
    fi_df = pd.DataFrame({'feature': nombres_traducidos, 'importance': importances})
    fi_df = fi_df.sort_values('importance', ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    bars = sns.barplot(data=fi_df, x='importance', y='feature', hue='feature', palette='rocket', legend=False)
    bars.bar_label(bars.containers[0], fmt='%.3f', fontsize=9)
    plt.title(f'Top {top_n} Variables Más Importantes (Feature Importance)', fontsize=14, fontweight='bold')
    plt.xlabel('Importancia Relativa')
    plt.ylabel('')
    plt.tight_layout()
    plt.savefig('outputs/figures/feature_importance.png', dpi=150)
    plt.close()


# ──────────────────────────────────────────────
# 7. REPORTE AUTOMÁTICO DE MÉTRICAS
# ──────────────────────────────────────────────
def generate_metrics_report(metrics, best_params, train_dist_before, train_dist_after):
    """
    Genera un reporte limpio en Markdown con las métricas del modelo.
    La idea es tener un archivo que pueda verse bonito directamente en GitHub
    sin necesidad de abrir logs con timestamps. Aprendí que documentar los resultados
    de forma estructurada vale más que cualquier print() en la consola.
    """
    logger.info("[7] Imprimiendo el Códice de Rendimiento (Reporte en Markdown)...")
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    report = f"""# 📈 Reporte de Métricas — ChurnSense

> Generado automáticamente por el pipeline de entrenamiento.  
> Última ejecución: **{timestamp}**

---

## Distribución de Clases

| Fase | Clase 0 (No Churn) | Clase 1 (Churn) |
|------|--------------------|-----------------|
| Antes de SMOTE | {train_dist_before.get(0, 'N/A')} | {train_dist_before.get(1, 'N/A')} |
| Después de SMOTE | {train_dist_after.get(0, 'N/A')} | {train_dist_after.get(1, 'N/A')} |

## Rendimiento del Modelo (25% Prueba)

| Métrica | Valor |
|---------|-------|
| Exactitud (Accuracy) | {metrics['accuracy']:.4f} |
| Precisión (Precision) | {metrics['precision']:.4f} |
| Recall | {metrics['recall']:.4f} |
| F1-Score | {metrics['f1']:.4f} |
| AUC-ROC | {metrics['auc_roc']:.4f} |

## Mejores Hiperparámetros

| Parámetro | Valor |
|-----------|-------|
| n_estimators | {best_params.get('n_estimators', 'N/A')} |
| learning_rate | {best_params.get('learning_rate', 'N/A')} |
| max_depth | {best_params.get('max_depth', 'N/A')} |
| subsample | {best_params.get('subsample', 'N/A')} |

## Gráficos Generados

- `outputs/figures/curva_roc.png` — Curva ROC
- `outputs/figures/matriz_confusion.png` — Matriz de Confusión
- `outputs/figures/feature_importance.png` — Importancia de Variables (Top 12)
- `outputs/figures/eda_distribucion_churn.png` — Distribución de Abandono
- `outputs/figures/eda_correlacion_variables.png` — Correlación con Churn
"""

    with open('outputs/reports/metricas_modelo.md', 'w', encoding='utf-8') as f:
        f.write(report)
    logger.info("    Reporte exportado --> outputs/reports/metricas_modelo.md")


# ──────────────────────────────────────────────
# 8. EXPORTACION DE ARTEFACTOS (.pkl)
# ──────────────────────────────────────────────
def save_artifacts(model, scaler, feature_names):
    """Guarda el modelo, escalador y columnas en disco para el módulo de predicción."""
    logger.info("[8] Sellando las Reliquias del Mechanicus (.pkl)...")
    joblib.dump(model,        'models/gb_model.pkl')
    joblib.dump(scaler,       'models/scaler.pkl')
    joblib.dump(feature_names,'models/model_columns.pkl')
    logger.info("    models/gb_model.pkl | models/scaler.pkl | models/model_columns.pkl  [OK]")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    print("=" * 60)
    print("   CHURNSENSE — Rito de Despertar del Cogitador v2.0")
    print("=" * 60)

    df_raw     = load_and_merge_data()
    df_encoded = clean_and_prepare_data(df_raw)

    run_eda(df_raw, df_encoded)

    model, scaler, X_test_scaled, y_test, feature_names = train_model(df_encoded)

    # evaluate_model ahora retorna las métricas y probabilidades
    # para poder alimentar el reporte automático sin recalcular nada
    metrics, y_prob = evaluate_model(model, X_test_scaled, y_test)
    plot_feature_importance(model, feature_names)

    # Recopilar las distribuciones de SMOTE para el reporte
    # (las recalculamos rápido aquí desde el dataset codificado)
    y_full = df_encoded['Churn']
    from sklearn.model_selection import train_test_split as _split
    _, _, y_tr, _ = _split(df_encoded.drop('Churn', axis=1), y_full,
                           test_size=0.25, random_state=42, stratify=y_full)
    dist_before = y_tr.value_counts().to_dict()
    smote_temp = SMOTE(random_state=42)
    _, y_res = smote_temp.fit_resample(
        df_encoded.drop('Churn', axis=1).iloc[:len(y_tr)], y_tr
    )
    dist_after = pd.Series(y_res).value_counts().to_dict()

    # Obtener los mejores hiperparámetros del modelo ya entrenado
    best_params = model.get_params()
    generate_metrics_report(metrics, best_params, dist_before, dist_after)

    save_artifacts(model, scaler, feature_names)

    logger.info("\n[OK] Pipeline completo. Todos los archivos generados exitosamente.")


if __name__ == "__main__":
    main()
