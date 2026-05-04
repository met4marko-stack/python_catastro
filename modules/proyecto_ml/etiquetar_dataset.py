import pandas as pd
import numpy as np

# El archivo que vamos a leer 
ARCHIVO_ENTRADA = 'data/dataset_ml_completo_v2.csv' 
# El nuevo archivo que vamos a crear 
ARCHIVO_SALIDA = 'data/dataset_ml_corregido.csv' 

def etiquetar_dataset_existente(df):
    """
    Toma un DataFrame existente, ignora la columna 'NIVEL_RIESGO' actual,
    y la recalcula basándose en las reglas de negocio de 5 factores.
    """
    
    # Asegurarnos de que las columnas necesarias existan
    features_requeridas = [
        'tipo_tramite_id', 
        'cantidad_propietarios', 
        'es_prop_horizontal', 
        'servicios_basicos_count',
        'superficie_levantamiento'
    ]
    if not all(col in df.columns for col in features_requeridas):
        print(f"Error: Al archivo {ARCHIVO_ENTRADA} le faltan columnas.")
        print(f"Asegúrate de que tenga: {features_requeridas}")
        return None

    print(f"Leyendo {len(df)} filas del dataset existente...")

    # Lista para guardar las nuevas etiquetas (respuestas correctas)
    nuevas_etiquetas_riesgo = []

    for idx, row in df.iterrows():
        puntaje = 0
        
        # --- INICIO DE LA LÓGICA DE REGLAS DE EXPERTO (Puntaje) ---

        # 1. Cantidad de propietarios
        if row['cantidad_propietarios'] > 5:
            puntaje += 80  # Muy complejo, muchas firmas
        elif row['cantidad_propietarios'] > 3:
            puntaje += 50
        elif row['cantidad_propietarios'] > 1:
            puntaje += 25  # Más de 1 siempre añade algo de complejidad

        # 2. Propiedad horizontal
        if row['es_prop_horizontal'] == True or row['es_prop_horizontal'] == 1:
            puntaje += 70  # PH es inherentemente complejo
            if row['cantidad_propietarios'] > 10:
                puntaje += 40 # PH + Múltiples dueños = Muy complejo

        # 3. Tipo de trámite (BASADO EN TU IMAGEN)
        tipo_id = row['tipo_tramite_id']
        
        # Riesgo Muy Alto: (División, Fraccionamiento PH, Legalización)
        if tipo_id in [2, 4, 9]: 
            puntaje += 80
        # Riesgo Alto: (Fusión, Construcción, Ampliación, Demolición)
        elif tipo_id in [3, 6, 7, 10]: 
            puntaje += 50
        # Riesgo Medio: (Aprobación de Lote Georeferenciado - es la base)
        elif tipo_id == 1:
            puntaje += 30
        # Riesgo Bajo: (Certificaciones simples)
        elif tipo_id in [5, 8]:
            puntaje += 10

        # 4. Servicios básicos
        if row['servicios_basicos_count'] < 2:
            puntaje += 40 # Predio muy irregular
        elif row['servicios_basicos_count'] < 3:
            puntaje += 20 # Predio con servicios limitados

        # 5. Superficie
        if row['superficie_levantamiento'] > 5000:
            puntaje += 45 # Predios muy grandes
        elif row['superficie_levantamiento'] > 1000:
            puntaje += 20 # Predios grandes
        elif row['superficie_levantamiento'] < 30:
            puntaje += 40 # Predios muy pequeños (posible irregularidad)
        
        # --- FIN DE LA LÓGICA DE REGLAS ---

        # Asignar etiqueta (0, 1, o 2) basado en el puntaje total
        if puntaje >= 120:
            riesgo = 2  # Alto
        elif puntaje >= 60:
            riesgo = 1  # Medio
        else:
            riesgo = 0  # Bajo
        
        nuevas_etiquetas_riesgo.append(riesgo)
    
    # Sobrescribimos la columna 'NIVEL_RIESGO' con las nuevas etiquetas correctas
    df['NIVEL_RIESGO'] = nuevas_etiquetas_riesgo
    
    print("📊 Distribución del dataset corregido:")
    print(df['NIVEL_RIESGO'].value_counts(normalize=True).sort_index())
    
    return df

# --- EJECUCIÓN PRINCIPAL ---
if __name__ == "__main__":
    print(f"🔧 Iniciando corrección de etiquetas para '{ARCHIVO_ENTRADA}'...")
    try:
        dataset_original = pd.read_csv(ARCHIVO_ENTRADA)
        
        # Convertir 'es_prop_horizontal' por si está como texto 'True'/'False'
        if 'es_prop_horizontal' in dataset_original.columns:
            dataset_original['es_prop_horizontal'] = dataset_original['es_prop_horizontal'].apply(
                lambda x: 1 if str(x).lower() == 'true' or str(x) == '1' else 0
            )

        dataset_corregido = etiquetar_dataset_existente(dataset_original)
        
        if dataset_corregido is not None:
            # Guardamos el "Libro de Texto Corregido"
            dataset_corregido.to_csv(ARCHIVO_SALIDA, index=False)
            print(f"\n✅ Dataset con etiquetas corregidas guardado en '{ARCHIVO_SALIDA}'")
            print("\n--- Próximos pasos ---")
            print("1. Ejecuta 'python train_model.py' para entrenar el modelo con este nuevo archivo.")
            print("2. Reinicia tu API de Flask con 'python app.py'.")

    except FileNotFoundError:
        print(f"❌ Error: No se encontró el archivo '{ARCHIVO_ENTRADA}'.")
        print("   Asegúrate de que esté en la carpeta 'data/'.")
    except Exception as e:
        print(f"Ocurrió un error inesperado: {e}")