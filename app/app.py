"""App de Ecommerse YWAP Store: interfaz de chat delante del endpoint del agente (Model Serving).

La App no contiene al agente: lo consulta con su propia identidad (service principal de la App) y le pasa
quién es el usuario, tomado del login de Databricks (encabezado X-Forwarded-Email), nunca del texto del chat.
"""
import json
import os
from pathlib import Path

from databricks.sdk import WorkspaceClient
from databricks_openai import DatabricksOpenAI
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

ENDPOINT = os.environ["SERVING_ENDPOINT"]          # valueFrom: el recurso del endpoint en app.yaml
w = WorkspaceClient()
openai = DatabricksOpenAI(workspace_client=w)        # cliente OpenAI autenticado con la identidad de la App
app = FastAPI()
INDEX = Path(__file__).parent / "static" / "index.html"

# Cómo se le muestra al usuario cada tool: en su idioma, no con el nombre técnico.
ETIQUETAS = {
    "mis_pedidos": "Revisó tus pedidos",
    "detalle_de_mi_pedido": "Revisó los productos de tu pedido",
    "mis_reviews": "Revisó tus reseñas",
    "entrega_de_mi_pedido": "Calculó la entrega de tu pedido",
    "estimar_fecha_entrega": "Estimó una fecha de entrega",
    "buscar_documentos": "Buscó en las políticas de la tienda",
    "consultar_genie": "Consultó las ventas de la tienda con Genie",
}


def usuario(request: Request) -> dict:
    email = request.headers.get("x-forwarded-email") or os.getenv("USUARIO_LOCAL", "")
    nombre = request.headers.get("x-forwarded-preferred-username") or email.split("@")[0]
    return {"email": email.lower(), "nombre": nombre}


def etiqueta(nombre_tool: str) -> str:
    corto = nombre_tool.split("__")[-1]          # las UC Functions llegan como catalogo__schema__funcion
    return ETIQUETAS.get(corto, corto.replace("_", " "))


def detalle(nombre_tool: str, salida: str) -> dict | None:
    """Lo que la interfaz puede mostrar de una tool: las fuentes del retriever o el SQL y la tabla de Genie."""
    try:
        datos = json.loads(salida)
    except (TypeError, ValueError):
        return None
    if nombre_tool == "buscar_documentos" and isinstance(datos, list):
        return {"fuentes": sorted({d.get("metadata", {}).get("doc_uri", "") for d in datos} - {""})}
    if nombre_tool == "consultar_genie" and isinstance(datos, dict):
        return {"sql": datos.get("sql", ""), "columnas": datos.get("columnas", []), "filas": datos.get("filas", [])[:10]}
    return None


class Mensaje(BaseModel):
    texto: str
    thread_id: str


class Opinion(BaseModel):
    trace_id: str
    util: bool
    comentario: str | None = None


@app.get("/")
def inicio():
    return FileResponse(INDEX)


@app.get("/api/yo")
def yo(request: Request):
    return usuario(request)


@app.post("/api/chat")
def chat(mensaje: Mensaje, request: Request):
    quien = usuario(request)
    # El cliente lo decide el login de Databricks, nunca el texto del chat.
    entradas = {"user": quien["email"], "thread_id": mensaje.thread_id}

    def eventos():
        nombres = {}                  # call_id -> nombre de la tool, para asociar cada resultado
        try:
            stream = openai.responses.create(
                model=ENDPOINT, input=[{"role": "user", "content": mensaje.texto}], stream=True,
                extra_body={"custom_inputs": entradas, "databricks_options": {"return_trace": True}})
            for evento in stream:
                item = getattr(evento, "item", None)
                if evento.type == "response.output_item.done" and item is not None:
                    if item.type == "function_call":
                        nombres[item.call_id] = item.name.split("__")[-1]
                        yield sse({"tipo": "tool", "id": item.call_id, "nombre": nombres[item.call_id],
                                   "etiqueta": etiqueta(item.name)})
                    elif item.type == "function_call_output":
                        extra = detalle(nombres.get(item.call_id, ""), item.output)
                        yield sse({"tipo": "resultado", "id": item.call_id, "detalle": extra})
                    elif item.type == "message":
                        texto = "".join(getattr(c, "text", "") for c in item.content)
                        yield sse({"tipo": "mensaje", "texto": texto})
                trace_id = buscar_trace_id(evento)
                if trace_id:
                    yield sse({"tipo": "traza", "trace_id": trace_id})
        except Exception as error:
            yield sse({"tipo": "error", "texto": f"No pude completar la consulta: {error}"})
        yield sse({"tipo": "fin"})

    return StreamingResponse(eventos(), media_type="text/event-stream")


def buscar_trace_id(evento) -> str | None:
    """Con return_trace, el endpoint agrega la traza en databricks_output al final de la respuesta."""
    datos = getattr(evento, "databricks_output", None) or (getattr(evento, "model_extra", None) or {}).get("databricks_output")
    if isinstance(datos, dict):
        return (datos.get("trace") or {}).get("info", {}).get("trace_id")
    return None


@app.post("/api/opinion")
def opinion(op: Opinion, request: Request):
    """El 👍/👎 del usuario queda como assessment HUMAN en la traza (Sesión 7)."""
    import mlflow
    from mlflow.entities import AssessmentSource, AssessmentSourceType

    mlflow.set_tracking_uri("databricks")
    mlflow.log_feedback(trace_id=op.trace_id, name="util_para_el_usuario", value=op.util, rationale=op.comentario,
                        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id=usuario(request)["email"]))
    return JSONResponse({"ok": True})


def sse(datos: dict) -> str:
    return f"data: {json.dumps(datos, ensure_ascii=False)}\n\n"
