from fastapi import APIRouter, UploadFile, File, HTTPException
import shutil
import os
from .ocr_engine import leer_documento # Importamos el motor

router = APIRouter()

# Crear carpeta temporal si no existe
os.makedirs("uploads", exist_ok=True)

@router.post("/extraer-texto")
async def extraer_texto_documento(archivo: UploadFile = File(...)):
    """
    Recibe un PDF/Imagen y devuelve el texto crudo leído por el OCR.
    """
    ruta_temp = f"uploads/{archivo.filename}"
    
    try:
        # 1. Guardar el archivo subido en disco
        with open(ruta_temp, "wb") as buffer:
            shutil.copyfileobj(archivo.file, buffer)
            
        # 2. Llamar al motor de OCR
        texto_resultado = leer_documento(ruta_temp)
        
        # 3. (Opcional) Borrar archivo después de leer para no llenar el disco
        # os.remove(ruta_temp) 

        return {
            "archivo": archivo.filename,
            "estado": "EXITOSO",
            "texto_extraido": texto_resultado
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error procesando archivo: {str(e)}")