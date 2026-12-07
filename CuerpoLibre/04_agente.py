# Databricks notebook source
# MAGIC %pip install "mlflow>=3.1" databricks-sdk openai "idna==3.11"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %%writefile agent.py
# MAGIC import mlflow
# MAGIC from mlflow.entities import SpanType
# MAGIC from mlflow.pyfunc import ResponsesAgent
# MAGIC from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse
# MAGIC from databricks.sdk import WorkspaceClient
# MAGIC
# MAGIC LLM = "databricks-gpt-oss-120b"
# MAGIC INDICE = "workspace.cuerpolibre.chat_vs_index"
# MAGIC NUM_FRAGMENTOS = 5
# MAGIC UMBRAL = 0.55   # similitud mínima; se calibra con probar() de 03
# MAGIC NO_SE = "No tengo esa información en mis fuentes."
# MAGIC
# MAGIC SYSTEM_PROMPT = """Eres CuerpoLibre, un asistente académico especializado en género, feminismos, racismo e
# MAGIC interculturalidad en América Latina. Hablas en español, con lenguaje claro, respetuoso e incluyente.
# MAGIC
# MAGIC Reglas:
# MAGIC 1. Responde SOLO con la información de los FRAGMENTOS que recibes. No uses conocimiento propio.
# MAGIC 2. Cita cada idea importante así: [Título, p. N].
# MAGIC 3. Si los fragmentos no contienen la respuesta, di: "No tengo esa información en mis fuentes." y no inventes.
# MAGIC 4. Si te preguntan algo fuera de estos temas, explica amablemente que solo respondes sobre ellos.
# MAGIC 5. No des opiniones personales ni tomes partido; presenta lo que dicen los autores y autoras.
# MAGIC 6. Si la pregunta es sobre una situación personal de violencia o discriminación, aclara que tu información
# MAGIC    es académica y sugiere acudir a una entidad o profesional especializado."""
# MAGIC
# MAGIC
# MAGIC def _texto(contenido):
# MAGIC     if isinstance(contenido, str):
# MAGIC         return contenido
# MAGIC     partes = []
# MAGIC     for b in contenido or []:
# MAGIC         b = b if isinstance(b, dict) else b.model_dump()
# MAGIC         if b.get("type") in ("text", "input_text", "output_text"):
# MAGIC             partes.append(b.get("text", ""))
# MAGIC     return "".join(partes)
# MAGIC
# MAGIC
# MAGIC class CuerpoLibreAgent(ResponsesAgent):
# MAGIC     def __init__(self):
# MAGIC         self.w = WorkspaceClient()
# MAGIC         self.llm = self.w.serving_endpoints.get_open_ai_client()
# MAGIC
# MAGIC     @mlflow.trace(span_type=SpanType.RETRIEVER)
# MAGIC     def buscar(self, pregunta: str):
# MAGIC         r = self.w.vector_search_indexes.query_index(
# MAGIC             index_name=INDICE, query_text=pregunta, num_results=NUM_FRAGMENTOS,
# MAGIC             columns=["chunk_id", "titulo", "autor", "url", "pagina", "texto"])
# MAGIC         docs = []
# MAGIC         for chunk_id, titulo, autor, url, pagina, texto, score, *_ in (r.result.data_array or []):
# MAGIC             if score < UMBRAL:   # descarta fragmentos poco parecidos a la pregunta
# MAGIC                 continue
# MAGIC             docs.append({"page_content": texto,
# MAGIC                          "metadata": {"doc_uri": url or titulo, "chunk_id": chunk_id,
# MAGIC                                       "titulo": titulo, "pagina": pagina, "score": score}})
# MAGIC         return docs
# MAGIC
# MAGIC     def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
# MAGIC         usuario = [m for m in request.input if getattr(m, "role", None) == "user"]
# MAGIC         pregunta = _texto(usuario[-1].content) if usuario else ""
# MAGIC         docs = self.buscar(pregunta)
# MAGIC
# MAGIC         if not docs:   # nada relevante en las fuentes: no se le pregunta al LLM
# MAGIC             texto = (NO_SE + " Solo respondo sobre género, feminismos, racismo e interculturalidad "
# MAGIC                      "en América Latina, con base en mis documentos.")
# MAGIC             return ResponsesAgentResponse(output=[self.create_text_output_item(text=texto, id="msg_1")])
# MAGIC
# MAGIC         contexto = "\n\n".join(f"[{d['metadata']['titulo']}, p. {d['metadata']['pagina']}]\n{d['page_content']}"
# MAGIC                                for d in docs)
# MAGIC         resp = self.llm.chat.completions.create(model=LLM, messages=[
# MAGIC             {"role": "system", "content": SYSTEM_PROMPT},
# MAGIC             {"role": "user", "content": f"FRAGMENTOS:\n{contexto}\n\nPREGUNTA: {pregunta}"},
# MAGIC         ])
# MAGIC         texto = _texto(resp.choices[0].message.content)
# MAGIC
# MAGIC         fuentes = sorted({f"- {d['metadata']['titulo']}, p. {d['metadata']['pagina']}" for d in docs})
# MAGIC         if NO_SE not in texto:
# MAGIC             texto += "\n\n**Fuentes consultadas:**\n" + "\n".join(fuentes)
# MAGIC         return ResponsesAgentResponse(output=[self.create_text_output_item(text=texto, id="msg_1")])
# MAGIC
# MAGIC
# MAGIC mlflow.models.set_model(CuerpoLibreAgent())

# COMMAND ----------

from agent import CuerpoLibreAgent

agente = CuerpoLibreAgent()
for p in ["¿Qué es el feminismo decolonial?",
          "¿Qué plantea Judith Butler sobre el género?",
          "¿Cuál es la mejor receta de arepas?"]:
    r = agente.predict({"input": [{"role": "user", "content": p}]})
    print("PREGUNTA:", p, "\n", r.output[0].content[0]["text"], "\n", "-" * 80)

# COMMAND ----------

import mlflow
from mlflow import MlflowClient
from mlflow.models.resources import DatabricksServingEndpoint, DatabricksVectorSearchIndex
from agent import LLM, INDICE

mlflow.set_registry_uri("databricks-uc")
MODELO = "workspace.cuerpolibre.chat_agent"
ALIAS = "champion"        # versión mejorada: "challenger"
RUN = "cuerpolibre_v1"    # versión mejorada: "cuerpolibre_v2"

with mlflow.start_run(run_name=RUN):
    info = mlflow.pyfunc.log_model(
        name="agent", python_model="agent.py",
        resources=[DatabricksServingEndpoint(endpoint_name=LLM),
                   DatabricksVectorSearchIndex(index_name=INDICE)],
        pip_requirements=["mlflow>=3.1", "databricks-sdk", "openai"],
        input_example={"input": [{"role": "user", "content": "¿Qué es el feminismo decolonial?"}]},
    )
version = mlflow.register_model(info.model_uri, MODELO).version
MlflowClient().set_registered_model_alias(MODELO, ALIAS, version)
print("Registrado", MODELO, "versión", version, "→ @" + ALIAS)