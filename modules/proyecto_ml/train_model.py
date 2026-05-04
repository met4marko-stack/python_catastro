import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

print(" INICIANDO ENTRENAMIENTO DE AMBOS MODELOS...")

# --- 1. Carga de Datos ---
try:
    df = pd.read_csv('data/dataset_ml_corregido.csv')
    print(f" Dataset CORREGIDO cargado: {len(df)} muestras.")
except FileNotFoundError:
    print(" Error: 'data/dataset_ml_corregido.csv' no encontrado.")
    print("   Por favor, ejecuta 'python etiquetar_dataset.py' primero.")
    exit()

# --- 2. Definición de Features y Targets ---
features_dias = [
    'tipo_tramite_id', 'año_ingreso', 'mes_ingreso', 'superficie_levantamiento',
    'sup_testimonio', 'es_prop_horizontal', 'cantidad_propietarios', 
    'servicios_basicos_count', 'discrepancia_superficies'
]
features_riesgo = [
    'tipo_tramite_id', 'cantidad_propietarios', 'es_prop_horizontal', 
    'servicios_basicos_count', 'superficie_levantamiento'
]
target_dias = 'DIAS_RESOLUCION'
target_riesgo = 'NIVEL_RIESGO'

X = df.copy()
y_dias = df[target_dias]
y_riesgo = df[target_riesgo]

# Convertir 'es_prop_horizontal' a 0/1
X['es_prop_horizontal'] = X['es_prop_horizontal'].astype(int)

# --- 3. Entrenamiento: Modelo de DÍAS (Linear Regression) ---
print("\n--- Entrenando modelo para 'Días de Resolución'...")
categorical_features_dias = ['tipo_tramite_id', 'es_prop_horizontal', 'año_ingreso', 'mes_ingreso']
numeric_features_dias = [f for f in features_dias if f not in categorical_features_dias]

preprocessor_dias = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features_dias),
        ('num', StandardScaler(), numeric_features_dias)
    ],
    remainder='passthrough'
)
pipeline_lr = Pipeline(steps=[
    ('preprocessor', preprocessor_dias),
    ('regressor', LinearRegression())
])
pipeline_lr.fit(X[features_dias], y_dias)
joblib.dump(pipeline_lr, 'models/modelo_regresion_dias.joblib')
print(" Modelo de Regresión (Pipeline) guardado.")

# --- 4. Entrenamiento: Modelo de RIESGO (Random Forest) ---
print("\n--- Entrenando modelo para 'Nivel de Riesgo'...")
X_riesgo_processed = X[features_riesgo].copy()

le_tipo = LabelEncoder()
X_riesgo_processed['tipo_tramite_id'] = le_tipo.fit_transform(X_riesgo_processed['tipo_tramite_id'])

# Dividir solo para ajustar el escalador
X_train_riesgo, _, y_train_riesgo, _ = train_test_split(
    X_riesgo_processed, y_riesgo, test_size=0.2, random_state=42, stratify=y_riesgo
)
scaler = StandardScaler()
cols_to_scale = ['cantidad_propietarios', 'servicios_basicos_count', 'superficie_levantamiento']
scaler.fit(X_train_riesgo[cols_to_scale])
X_riesgo_scaled = X_riesgo_processed.copy()
X_riesgo_scaled[cols_to_scale] = scaler.transform(X_riesgo_processed[cols_to_scale])

modelo_rf = RandomForestClassifier(
    n_estimators=200, max_depth=15, min_samples_split=10, min_samples_leaf=5,
    max_features='sqrt', random_state=42, class_weight='balanced', n_jobs=-1
)
modelo_rf.fit(X_riesgo_scaled, y_riesgo)
print(" Modelo de Riesgo entrenado.")

joblib.dump(modelo_rf, 'models/modelo_random_forest_riesgo.joblib')
joblib.dump(scaler, 'models/escalador_riesgo_rf.joblib')
joblib.dump(le_tipo, 'models/label_encoder_rf.joblib')
print(" Modelo de Riesgo y preprocesadores guardados.")
print("\n🎉 Proceso de entrenamiento completado.")