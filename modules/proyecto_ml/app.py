from flask import Flask, request, jsonify
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# --- Cargar TODOS los modelos ---
try:
    # Modelo de DÍAS (Pipeline completo)
    modelo_dias_pipeline = joblib.load('models/modelo_regresion_dias.joblib')
    print("✅ Modelo de Regresión (Días) cargado.")

    # Modelo de RIESGO (3 archivos)
    modelo_rf = joblib.load('models/modelo_random_forest_riesgo.joblib')
    scaler_riesgo = joblib.load('models/escalador_riesgo_rf.joblib')
    label_encoder_riesgo = joblib.load('models/label_encoder_rf.joblib')
    print("✅ Modelo de Clasificación (Riesgo) y preprocesadores cargados.")
    
except FileNotFoundError:
    print("❌ Error: Faltan archivos de modelo. Ejecuta 'python train_model.py' primero.")
    modelo_dias_pipeline = modelo_rf = scaler_riesgo = label_encoder_riesgo = None

# Definir los 5 factores que el modelo de riesgo espera
FEATURES_RIESGO = [
    'tipo_tramite_id', 
    'cantidad_propietarios', 
    'es_prop_horizontal', 
    'servicios_basicos_count',
    'superficie_levantamiento'
]

# Definir las 9 características que el modelo de días espera
FEATURES_DIAS = [
    'tipo_tramite_id', 'año_ingreso', 'mes_ingreso', 'superficie_levantamiento',
    'sup_testimonio', 'es_prop_horizontal', 'cantidad_propietarios', 
    'servicios_basicos_count', 'discrepancia_superficies'
]

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint único que devuelve AMBAS predicciones"""
    if not all([modelo_dias_pipeline, modelo_rf, scaler_riesgo, label_encoder_riesgo]):
        return jsonify({'error': 'Servicio de ML no inicializado.'}), 503

    try:
        datos_entrada = request.get_json()
        
        
        # 1. Validar y CONVERTIR todos los datos a tipos numéricos
        datos_limpios = {}
        todos_los_campos = set(FEATURES_DIAS + FEATURES_RIESGO) # Lista única de todos los campos

        try:
            for field in todos_los_campos:
                if field not in datos_entrada:
                    return jsonify({'error': f'Campo faltante: {field}'}), 400
                
                # Convertir a INT o FLOAT
                if field in ['superficie_levantamiento', 'sup_testimonio', 'discrepancia_superficies']:
                    datos_limpios[field] = float(datos_entrada[field])
                else:
                    datos_limpios[field] = int(datos_entrada[field])
                    
        except (ValueError, TypeError) as e:
            return jsonify({'error': f'Error en el tipo de dato de entrada: {e}. Se esperaba un número.'}), 400
        
        # ==========================================================
        # ▲▲▲ FIN DE LA CORRECCIÓN DE ERRORES ▲▲▲
        # ==========================================================

        # --- 1. Predicción de RIESGO (Random Forest) ---
        
        # 1a. Preparar datos para el modelo de RIESGO
        datos_riesgo_df = pd.DataFrame([datos_limpios])
        
        # 1b. Preprocesar datos de RIESGO
        try:
            # Codificar 'tipo_tramite_id' (Arregla error 'unseen labels')
            datos_riesgo_df['tipo_tramite_id'] = label_encoder_riesgo.transform(datos_riesgo_df['tipo_tramite_id'])
        except ValueError:
            datos_riesgo_df['tipo_tramite_id'] = -1 # Categoría desconocida
            
        cols_to_scale = ['cantidad_propietarios', 'servicios_basicos_count', 'superficie_levantamiento']
        datos_riesgo_df[cols_to_scale] = scaler_riesgo.transform(datos_riesgo_df[cols_to_scale])
        datos_riesgo_listos = datos_riesgo_df[FEATURES_RIESGO]

        # 1c. Predecir RIESGO
        prediccion_idx = modelo_rf.predict(datos_riesgo_listos)[0]
        probabilidades = modelo_rf.predict_proba(datos_riesgo_listos)[0]
        niveles_riesgo = {0: 'Bajo', 1: 'Medio', 2: 'Alto'}
        nivel = niveles_riesgo.get(int(prediccion_idx), 'Indeterminado')
        factores = generar_factores_detallados(datos_limpios) # Usamos los datos limpios

        # --- 2. Predicción de DÍAS (Regresión Lineal) ---
        
        # 2a. Preparar datos para el pipeline de DÍAS
        datos_dias_df = pd.DataFrame([datos_limpios])
        
        # 2b. Predecir DÍAS (el pipeline maneja su propio preprocesamiento)
        prediccion_dias = modelo_dias_pipeline.predict(datos_dias_df[FEATURES_DIAS])[0]
        
        # --- 3. Compilar Respuesta ---
        respuesta = {
            'modelo_riesgo': 'Random Forest Classifier (5 Factores)',
            'nivel_riesgo': nivel,
            'probabilidad_bajo': round(probabilidades[0] * 100, 2),
            'probabilidad_medio': round(probabilidades[1] * 100, 2),
            'probabilidad_alto': round(probabilidades[2] * 100, 2),
            'factores_identificados': factores,
            'color_riesgo': get_color_riesgo(nivel),
            'dias_prediccion': round(prediccion_dias)
        }
        
        return jsonify(respuesta)
        
    except Exception as e:
        return jsonify({'error': f'Error en predicción ML: {str(e)}'}), 500

def generar_factores_detallados(datos):
    factores = []
    
    # 1. Cantidad de propietarios (Ahora 'datos' tiene números)
    if datos['cantidad_propietarios'] > 5:
        factores.append(f"Múltiples propietarios ({datos['cantidad_propietarios']}) - Alta complejidad")
    elif datos['cantidad_propietarios'] > 3:
        factores.append(f"Varios propietarios ({datos['cantidad_propietarios']}) - Requiere consentimientos")
    
    # 2. Propiedad horizontal
    if datos['es_prop_horizontal']:
        factores.append("Propiedad horizontal - Requiere documentación específica")
    
    # 3. Tipo de trámite complejo
    tramites_muy_complejos = [2, 4, 9]
    tramites_complejos = [3, 6, 7, 10]
    if datos['tipo_tramite_id'] in tramites_muy_complejos:
        factores.append("Tipo de trámite (División / P.H. / Legalización) - Alta complejidad técnica/legal")
    elif datos['tipo_tramite_id'] in tramites_complejos:
        factores.append("Tipo de trámite (Fusión / Construcción) - Complejidad media")
    
    # 4. Servicios básicos
    if datos['servicios_basicos_count'] < 2:
        factores.append(f"Servicios básicos insuficientes ({datos['servicios_basicos_count']}/5) - Posible situación irregular")
    
    # 5. Superficie (Ahora 'superficie' es un float)
    superficie = datos['superficie_levantamiento']
    if superficie > 5000:
        factores.append(f"Superficie muy grande ({int(superficie)} m²) - Revisión técnica especial")
    elif superficie < 30:
        factores.append(f"Superficie muy pequeña ({int(superficie)} m²) - Posible lote residual")
    
    if not factores:
        factores.append("Trámite con características estándar.")
    return factores

def get_color_riesgo(nivel):
    return {'Bajo': 'success', 'Medio': 'warning', 'Alto': 'danger'}.get(nivel, 'secondary')

if __name__ == '__main__':
    print("🌐 Iniciando servidor ML API (Días + Riesgo) en puerto 5000...")
    app.run(debug=True, port=5000)