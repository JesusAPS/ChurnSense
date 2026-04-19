import pandas as pd
import joblib

def load_prediction_model():
    """Carga el modelo pre-entrenado, el escalador y el orden de columnas esperado"""
    try:
        model = joblib.load('models/gb_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        expected_cols = joblib.load('models/model_columns.pkl')
        return model, scaler, expected_cols
    except FileNotFoundError:
        print("Error: No se encontraron los archivos .pkl en 'models/'. Por favor corre 'churn_train.py' primero.")
        return None, None, None

def preprocesar_entrada(data_dict, expected_columns):
    """
    Toma un diccionario con datos de un nuevo cliente, lo convierte a un 
    Dataframe, aplica Dummies y se adecúa a las columnas que espera el modelo.
    """
    df = pd.DataFrame([data_dict])
    
    # Transformar a numéricos si están en texto en la entrada
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(0, inplace=True)
    
    # Seleccionar columnas categóricas a transformar
    categorical_cols = df.select_dtypes(include=['object']).columns
    df_encoded = pd.get_dummies(df, columns=categorical_cols)

    # Alinear este dataframe a la estructura de columnas que aprendió el modelo durante "Train"
    # Si falta alguna de las dummies originales (ej. no mandaron ese genero), se rellena con False/0
    df_aligned = pd.DataFrame(columns=expected_columns)
    
    # Usar concat() para realinear columnas (sin llenar con ceros inicialmente) en Pandas Moderno
    df_aligned = pd.concat([df_aligned, df_encoded], axis=0, ignore_index=True)
    
    # Asegurarnos de que las columnas faltantes queden como numéricas (0) y desechar columnas extra no vistas
    df_aligned = df_aligned.fillna(0)
    df_aligned = df_aligned[expected_columns]
    
    return df_aligned

def predict_single_customer():
    print("=== ORÁCULO DE PREDICCIÓN CHURNSENSE: ESCÁNER DE LEALTAD ===\n")
    
    model, scaler, expected_cols = load_prediction_model()
    
    if not model: return

    # Simulamos un nuevo cliente que acaba de entrar por API / Interfaz de usuario
    print("Ingresando registros del nuevo ciudadano en el Cogitador...")
    nuevo_cliente = {
        'tenure': 2,
        'MonthlyCharges': 89.5,
        'TotalCharges': '179.0',
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'No',
        'Dependents': 'No',
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'No',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check'
    }

    print("Iniciando ritos de purificación de datos (Pipeline)...")
    df_processed = preprocesar_entrada(nuevo_cliente, expected_cols)
    
    # Toca pasarlo por el Scaler entrenado
    X_scaled = scaler.transform(df_processed)

    # Hacer la predicción
    prediccion = model.predict(X_scaled)[0]
    probabilidad = model.predict_proba(X_scaled)[0][1] * 100 

    print("\n--- VEREDICTO DEL ESPÍRITU DE LA MÁQUINA ---")
    if prediccion == 1:
        print(f"⚠️ HEREJÍA DETECTADA: El Cogitador predice que el sujeto abandonará el Imperio.")
    else:
        print(f"✅ SIERVO LEAL: El escáner confirma que el ciudadano se mantendrá firme.")
        
    print(f"Nivel de Corrupción (Probabilidad): {probabilidad:.2f}%")

if __name__ == "__main__":
    predict_single_customer()
