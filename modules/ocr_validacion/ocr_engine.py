import pytesseract
from pdf2image import convert_from_path
import cv2
import numpy as np
from PIL import Image
import platform
import os

# CONFIGURACIÓN DE RUTAS (Solo necesario si Windows no encuentra los programas)
# Si agregaste todo al PATH, esto podría no ser necesario, pero es más seguro dejarlo así.
if platform.system() == "Windows":
    # 1. Ruta de Tesseract (Verifica que sea esta)
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    
    # 2. Ruta de Poppler (La que agregaste al PATH)
    # Si te da error, descomenta la línea de abajo y pon tu ruta exacta a la carpeta bin:
    # POPPLER_PATH = r'C:\Program Files\poppler\Library\bin'
    pass

def leer_documento(ruta_archivo: str):
    """
    Lee un archivo (PDF o Imagen) y devuelve el texto extraído.
    """
    print(f"📄 Procesando documento: {ruta_archivo}")
    texto_completo = ""

    try:
        # CASO A: Es un PDF
        if ruta_archivo.lower().endswith('.pdf'):
            print("   -> Detectado como PDF. Convirtiendo a imágenes...")
            
            # Si agregaste Poppler al PATH, no necesitas el argumento 'poppler_path'
            # Si falla, úsalo así: convert_from_path(ruta_archivo, poppler_path=POPPLER_PATH)
            imagenes = convert_from_path(ruta_archivo)
            
            for i, img in enumerate(imagenes):
                print(f"   -> Leyendo página {i+1}...")
                texto_pagina = procesar_imagen(img)
                texto_completo += f"\n--- PÁGINA {i+1} ---\n{texto_pagina}"

        # CASO B: Es una Imagen (JPG, PNG, etc.)
        else:
            print("   -> Detectado como Imagen.")
            img = Image.open(ruta_archivo)
            texto_completo = procesar_imagen(img)

        return texto_completo

    except Exception as e:
        print(f"❌ Error crítico en OCR: {e}")
        return f"ERROR_LECTURA: {str(e)}"

def procesar_imagen(imagen_pil):
    """
    Pre-procesamiento con OpenCV para mejorar la lectura.
    """
    # 1. Convertir de PIL a OpenCV (numpy)
    img = np.array(imagen_pil)
    
    # 2. Si tiene color (RGB), pasar a escala de grises
    if len(img.shape) == 3: 
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # 3. Binarización (Blanco y Negro puro) para eliminar sombras/ruido
    # Otsu thresholding determina el mejor umbral automáticamente
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Extraer texto con Tesseract (Español)
    # config='--psm 1' ayuda a detectar texto en documentos desordenados
    texto = pytesseract.image_to_string(img, lang='spa', config='--psm 1')
    
    return texto