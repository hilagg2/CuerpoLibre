import mlflow
from mlflow.entities import SpanType
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse
from databricks.sdk import WorkspaceClient

LLM = "databricks-gpt-oss-120b"
INDICE = "workspace.cuerpolibre.chat_vs_index"
NUM_FRAGMENTOS = 5
UMBRAL = 0.55   # similitud mínima; se calibra con probar() de 03
NO_SE = "No tengo esa información en mis fuentes."

SYSTEM_PROMPT = """Eres CuerpoLibre, un asistente académico especializado en género, feminismos, racismo e
interculturalidad en América Latina. Hablas en español, con lenguaje claro, respetuoso e incluyente.

Reglas:
1. Responde SOLO con la información de los FRAGMENTOS que recibes. No uses conocimiento propio.
2. Cita cada idea importante así: [Título, p. N].
3. Si los fragmentos no contienen la respuesta, di: "No tengo esa información en mis fuentes." y no inventes.
4. Si te preguntan algo fuera de estos temas, explica amablemente que solo respondes sobre ellos.
5. No des opiniones personales ni tomes partido; presenta lo que dicen los autores y autoras.
6. Si la pregunta es sobre una situación personal de violencia o discriminación, aclara que tu información
   es académica y sugiere acudir a una entidad o profesional especializado."""


def _texto(contenido):
    if isinstance(contenido, str):
        return contenido
    partes = []
    for b in contenido or []:
        b = b if isinstance(b, dict) else b.model_dump()
        if b.get("type") in ("text", "input_text", "output_text"):
            partes.append(b.get("text", ""))
    return "".join(partes)


class CuerpoLibreAgent(ResponsesAgent):
    def __init__(self):
        self.w = WorkspaceClient()
        self.llm = self.w.serving_endpoints.get_open_ai_client()

    @mlflow.trace(span_type=SpanType.RETRIEVER)
    def buscar(self, pregunta: str):
        r = self.w.vector_search_indexes.query_index(
            index_name=INDICE, query_text=pregunta, num_results=NUM_FRAGMENTOS,
            columns=["chunk_id", "titulo", "autor", "url", "pagina", "texto"])
        docs = []
        for chunk_id, titulo, autor, url, pagina, texto, score, *_ in (r.result.data_array or []):
            if score < UMBRAL:   # descarta fragmentos poco parecidos a la pregunta
                continue
            docs.append({"page_content": texto,
                         "metadata": {"doc_uri": url or titulo, "chunk_id": chunk_id,
                                      "titulo": titulo, "pagina": pagina, "score": score}})
        return docs

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        usuario = [m for m in request.input if getattr(m, "role", None) == "user"]
        pregunta = _texto(usuario[-1].content) if usuario else ""
        docs = self.buscar(pregunta)

        if not docs:   # nada relevante en las fuentes: no se le pregunta al LLM
            texto = (NO_SE + " Solo respondo sobre género, feminismos, racismo e interculturalidad "
                     "en América Latina, con base en mis documentos.")
            return ResponsesAgentResponse(output=[self.create_text_output_item(text=texto, id="msg_1")])

        contexto = "\n\n".join(f"[{d['metadata']['titulo']}, p. {d['metadata']['pagina']}]\n{d['page_content']}"
                               for d in docs)
        resp = self.llm.chat.completions.create(model=LLM, messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"FRAGMENTOS:\n{contexto}\n\nPREGUNTA: {pregunta}"},
        ])
        texto = _texto(resp.choices[0].message.content)

        fuentes = sorted({f"- {d['metadata']['titulo']}, p. {d['metadata']['pagina']}" for d in docs})
        if NO_SE not in texto:
            texto += "\n\n**Fuentes consultadas:**\n" + "\n".join(fuentes)
        return ResponsesAgentResponse(output=[self.create_text_output_item(text=texto, id="msg_1")])


mlflow.models.set_model(CuerpoLibreAgent())
