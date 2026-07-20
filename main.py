import os
import json
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from supabase import create_client, Client
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Optional
import httpx

# 1. Cargar variables de entorno y conectar a Supabase
load_dotenv()
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Faltan las credenciales de Supabase en el archivo .env")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# 2. Inicializar FastAPI
app = FastAPI(title="BIM Intelligence API", version="1.0")

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"mensaje": "BIM Backend Operativo 🚀"}

# ==========================================
# 3. ENDPOINT ETL (Sprint 1)
# ==========================================
@app.post("/api/v1/metadata/upload")
async def upload_bim_metadata(
    proyecto_id: str = Form(...),
    disciplina: str = Form(...),
    file: UploadFile = File(...)
):
    if not file.filename.endswith('.json'):
        raise HTTPException(status_code=400, detail="El archivo debe ser un JSON.")

    try:
        contenido_bytes = await file.read()
        datos_crudos = json.loads(contenido_bytes.decode('utf-8'))
        datos_limpios = []

        def limpiar_e_inyectar(revit_id, metadata_dict):
            if isinstance(metadata_dict, dict):
                metadata_filtrada = {k: v for k, v in metadata_dict.items() if v != "N/A" and v != ""}
                if metadata_filtrada:
                    datos_limpios.append({
                        "proyecto_id": proyecto_id,
                        "uuid": str(revit_id),
                        "categoria": metadata_filtrada.get("Categoria", metadata_filtrada.get("Category", "Desconocido")),
                        "disciplina": disciplina,
                        "metadata": metadata_filtrada
                    })

        if isinstance(datos_crudos, dict):
            for revit_id, metadata in datos_crudos.items():
                limpiar_e_inyectar(revit_id, metadata)
                
        elif isinstance(datos_crudos, list):
            for item in datos_crudos:
                if isinstance(item, dict):
                    for revit_id, metadata in item.items():
                        limpiar_e_inyectar(revit_id, metadata)

        if not datos_limpios:
             raise HTTPException(status_code=400, detail="El JSON no contenía datos útiles después del filtrado.")

        response = supabase.table("elementos_bim").insert(datos_limpios).execute()

        return {
            "mensaje": "Metadata procesada e inyectada con éxito",
            "elementos_procesados": len(datos_limpios),
            "disciplina": disciplina
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al procesar los datos: {str(e)}")

# ==========================================
# 4. MODELOS DE DATOS PARA RAG MULTIMODAL
# ==========================================
class MultimodalRAGRequest(BaseModel):
    pregunta: str
    uuid_elemento: Optional[str] = None
    imagen_base64: Optional[str] = None

def limpiar_base64(data_url: str) -> str:
    if "," in data_url:
        return data_url.split(",")[1]
    return data_url

# ==========================================
# 5. ENDPOINT DE INFERENCIA (LLaVA - API Chat)
# ==========================================
@app.post("/api/v1/intelligence/chat")
async def consultar_asistente_bim(request: MultimodalRAGRequest):
    contexto_json_str = ""
    info_general = "Análisis general de la vista 3D."

    # Buscar en Supabase por UUID
    if request.uuid_elemento and request.uuid_elemento != "S/N":
        try:
            response = supabase.table("elementos_bim") \
                .select("categoria, disciplina, metadata") \
                .eq("uuid", str(request.uuid_elemento)) \
                .execute()
            
            if response.data:
                elemento = response.data[0]
                contexto_json_str = json.dumps(elemento['metadata'], indent=2, ensure_ascii=False)
                info_general = f"Categoría BIM: {elemento['categoria']} | Disciplina: {elemento['disciplina']}"
            else:
                info_general = "Elemento seleccionado no encontrado en la base de datos."
        except Exception as e:
            print(f"⚠️ Error al leer Supabase: {e}")
            info_general = "No se pudieron recuperar los metadatos."
# 2. Preparar el Prompt Dinámico con Divulgación Progresiva y Control de Alucinaciones
    # 2. Preparar el Prompt Dinámico con Control Anti-Fugas (Anti-Leakage)
    if contexto_json_str:
        prompt_sistema = """
        Eres el asistente virtual de este gemelo digital BIM. 
        
        REGLAS ESTRICTAS DE FORMATO (¡OBLIGATORIO!):
        1. NUNCA te presentes repitiendo tus instrucciones (No digas "Soy el asistente" ni "Hablo en español").
        2. NUNCA uses prefijos como "Pregunta:" o "Respuesta:". Ve directo al grano.
        3. Habla de forma conversacional, directa y natural.
        
        REGLAS DE TRADUCCIÓN:
        1. Traduce categorías BIM del inglés al español: "Wall" -> Muro, "Door" -> Puerta, "Window" -> Ventana, "Floor" -> Suelo/Piso, "Roof" -> Cubierta/Techo, "Column" -> Columna.
        2. No digas "Pertenece a la familia X", di simplemente: "Esto es un(a) [elemento]".
        
        REGLAS DE COMPORTAMIENTO:
        1. PREGUNTAS GENERALES: Si te preguntan "¿Qué es esto?", responde en 1 oración indicando qué elemento es.
        2. DEDUCCIÓN TÉCNICA: Si piden un dato concreto (ej. material), búscalo en el JSON. Si no hay un campo "Material", revisa "Type", "Tipo" o "Name" para deducirlo.
        3. REGLA DE ORO: Si es imposible deducir el dato del JSON, di EXACTAMENTE: "El modelo BIM actual no especifica esta información."
        """
    else:
        prompt_sistema = """
        Eres el asistente virtual de este gemelo digital.
        
        REGLAS ESTRICTAS:
        1. NUNCA uses prefijos como "Respuesta:". No te presentes.
        2. Analiza la IMAGEN adjunta y responde a la duda de forma breve (1 o 2 oraciones).
        3. Usa lenguaje sencillo. Si te preguntan detalles que no ves en la foto, admite que no los sabes.
        """

    # Cambiamos el formato para que no parezca un cuestionario
    prompt_usuario = f"El usuario dice: '{request.pregunta}'\n\n"
    
    if contexto_json_str:
        prompt_usuario += f"--- METADATOS BIM DISPONIBLES EN JSON ---\n{contexto_json_str}\n\n"
    
    prompt_usuario += "Responde directamente respetando tus REGLAS ESTRICTAS DE FORMATO."
    LLAVA_SERVER_URL = "http://localhost:11434/api/chat"
    
    mensajes = [
        {"role": "system", "content": prompt_sistema},
        {"role": "user", "content": prompt_usuario}
    ]

    if request.imagen_base64:
        base64_limpio = limpiar_base64(request.imagen_base64)
        if base64_limpio:
            mensajes[1]["images"] = [base64_limpio]

    payload = {
        "model": "llava",
        "messages": mensajes,
        "stream": False,
        "options": {
            "temperature": 0.1
        }
    }

    try:
        async with httpx.AsyncClient() as client:
            response_llm = await client.post(LLAVA_SERVER_URL, json=payload, timeout=120.0)
            
            if response_llm.status_code != 200:
                print(f"⚠️ Error interno de Ollama: {response_llm.text}")
                return {
                    "asistente_respuesta": "❌ El motor de IA devolvió un error. Asegúrate de que el modelo LLaVA esté correctamente instalado.",
                    "uuid_consultado": request.uuid_elemento,
                    "con_soporte_visual": bool(request.imagen_base64)
                }
            
            resultado = response_llm.json()
            respuesta_texto = resultado.get("message", {}).get("content", "No pude generar una respuesta.")
            
            return {
                "asistente_respuesta": respuesta_texto,
                "uuid_consultado": request.uuid_elemento,
                "con_soporte_visual": bool(request.imagen_base64)
            }
            
    except httpx.TimeoutException:
        print("⚠️ Ollama tardó demasiado en responder.")
        return {
            "asistente_respuesta": "⏱️ El modelo tardó demasiado en responder. Intenta nuevamente.",
            "uuid_consultado": request.uuid_elemento,
            "con_soporte_visual": bool(request.imagen_base64)
        }
    except Exception as exc:
        print(f"⚠️ Falla de conexión con Ollama: {exc}")
        return {
            "asistente_respuesta": "🔌 Sin conexión con Ollama. Asegúrate de que la aplicación esté abierta.",
            "uuid_consultado": request.uuid_elemento,
            "con_soporte_visual": bool(request.imagen_base64)
        }