# main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os

# Importamos el router del módulo de OCR
# Asegúrate de que existe el archivo: modules/ocr_validacion/router.py
from modules.ocr_validacion.router import router as ocr_router

# Creamos la aplicación
app = FastAPI(title="Microservicio OCR Catastro", version="1.0.0")

# --- CONFIGURACIÓN CORS (CRUCIAL PARA LARAVEL) ---
# Esto permite que tu Laravel (puerto 80 o 8080) pueda enviar archivos a este Python (puerto 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción, cambia "*" por la URL de tu Laravel
    allow_credentials=True,
    allow_methods=["*"],  # Permite POST, GET, OPTIONS, etc.
    allow_headers=["*"],
)

# --- REGISTRO DE RUTAS ---
# La URL para acceder será: http://localhost:8000/api/v1/ocr/extraer-texto
app.include_router(ocr_router, prefix="/api/v1/ocr", tags=["Validación Documental"])

# --- RUTA DE PRUEBA (PING) ---
@app.get("/")
def home():
    return {
        "estado": "Online", 
        "servicio": "Motor de OCR y Validación Documental",
        "docs": "Ve a /docs para probar el sistema"
    }

# --- ARRANQUE DEL SERVIDOR ---
if __name__ == "__main__":
    # Crea la carpeta de uploads si no existe, para evitar errores al iniciar
    os.makedirs("uploads", exist_ok=True)
    
    print("🚀 Iniciando servidor de OCR en http://localhost:8000")
    # 'reload=True' hace que el servidor se reinicie solo si cambias el código (útil para desarrollar)
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)