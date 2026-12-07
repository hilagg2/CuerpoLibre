# Databricks notebook source
# MAGIC %pip install databricks-vectorsearch "idna==3.11"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient

CAT = "workspace.cuerpolibre"
VS_ENDPOINT = "cuerpolibre_vs"          # si ya tienes uno en Calcular → Vector Search, pon ese nombre
INDICE = f"{CAT}.chat_vs_index"

vsc = VectorSearchClient(disable_notice=True)
existentes = [e["name"] for e in vsc.list_endpoints().get("endpoints", [])]
print("Endpoints existentes:", existentes)
if VS_ENDPOINT not in existentes:
    vsc.create_endpoint_and_wait(name=VS_ENDPOINT, endpoint_type="STANDARD")
print("Endpoint listo:", VS_ENDPOINT)

# COMMAND ----------

import time
idx = vsc.get_index(VS_ENDPOINT, INDICE)
while not idx.describe().get("status", {}).get("ready", False):
    print("Indexando…", idx.describe().get("status", {}).get("message", ""))
    time.sleep(30)
print("Índice listo")

# COMMAND ----------

def probar(pregunta, n=5):
    r = idx.similarity_search(query_text=pregunta,
                              columns=["titulo", "pagina", "texto"], num_results=n)
    for fila in r["result"]["data_array"]:
        print(f"[{fila[0]}, p. {fila[1]}]  score={fila[-1]:.3f}\n   {fila[2][:200]}…\n")

probar("¿Qué es la performatividad de género según Judith Butler?")
probar("¿Qué es el feminismo decolonial?")
probar("¿Cómo se manifiesta el racismo estructural en Colombia?")

# COMMAND ----------

print(spark.table("workspace.cuerpolibre.gold_fragmentos").columns)

# COMMAND ----------

vsc.delete_index(endpoint_name=VS_ENDPOINT, index_name=INDICE)
print("Índice borrado")

# COMMAND ----------

vsc.create_delta_sync_index(
    endpoint_name=VS_ENDPOINT,
    index_name=INDICE,
    source_table_name=f"{CAT}.gold_fragmentos",
    pipeline_type="TRIGGERED",
    primary_key="chunk_id",
    embedding_source_column="texto",
    embedding_model_endpoint_name="databricks-gte-large-en",
)

# COMMAND ----------

idx = vsc.get_index(VS_ENDPOINT, INDICE)
estado = idx.describe().get("status", {})
print("Listo:", estado.get("ready"))
print("Filas indexadas:", estado.get("indexed_row_count"))
print("Mensaje:", estado.get("message"))

# COMMAND ----------

import time
idx = vsc.get_index(VS_ENDPOINT, INDICE)
while not idx.describe().get("status", {}).get("ready", False):
    estado = idx.describe().get("status", {})
    print("Indexando…", estado.get("indexed_row_count"), "filas")
    time.sleep(30)
print("Índice listo")

# COMMAND ----------

idx = vsc.get_index(VS_ENDPOINT, INDICE)
idx.sync()

# COMMAND ----------

idx = vsc.get_index(VS_ENDPOINT, INDICE)

def probar(pregunta, n=5):
    r = idx.similarity_search(query_text=pregunta,
                              columns=["titulo", "pagina", "texto"], num_results=n)
    filas = r.get("result", {}).get("data_array", [])
    print(f"\n### {pregunta}  ({len(filas)} resultados)")
    for fila in filas:
        print(f"[{fila[0]}, p. {int(fila[1])}]  score={fila[-1]:.3f}\n   {fila[2][:200]}…\n")

probar("¿Qué es la performatividad de género según Judith Butler?")
probar("¿Qué es el feminismo decolonial?")
probar("¿Cómo se manifiesta el racismo estructural en Colombia?")

# COMMAND ----------

import time
from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient(disable_notice=True)
idx = vsc.get_index(endpoint_name="TU_ENDPOINT", index_name="catalogo.esquema.tu_indice")

for intento in range(20):          # máximo ~10 minutos esperando
    try:
        idx.sync()
        print("Sync lanzado")
        break
    except Exception as e:
        if "not ready to sync" in str(e):
            estado = idx.describe().get("status", {})
            print("Esperando que termine la carga anterior…", estado.get("indexed_row_count"), "filas")
            time.sleep(30)
        else:
            raise
else:
    print("El índice no quedó listo después de 20 intentos")

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient
vsc = VectorSearchClient(disable_notice=True)

for ep in vsc.list_endpoints().get("endpoints", []):
    print("ENDPOINT:", ep["name"])
    for ix in vsc.list_indexes(ep["name"]).get("vector_indexes", []):
        print("   índice:", ix["name"])

# COMMAND ----------

import time
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient(disable_notice=True)
idx = vsc.get_index(endpoint_name="cuerpolibre_vs", index_name="workspace.cuerpolibre.chat_vs_index")

for intento in range(20):
    try:
        idx.sync()
        print("Sync lanzado")
        break
    except Exception as e:
        if "not ready to sync" in str(e):
            estado = idx.describe().get("status", {})
            print("Esperando que termine la carga anterior…", estado.get("indexed_row_count"), "filas")
            time.sleep(30)
        else:
            raise

# COMMAND ----------

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient(disable_notice=True)
idx = vsc.get_index(endpoint_name="cuerpolibre_vs", index_name="workspace.cuerpolibre.chat_vs_index")

# Averiguar las columnas del índice
info = idx.describe()
pk = info.get("primary_key")
spec = info.get("delta_sync_index_spec") or info.get("direct_access_index_spec") or {}
fuentes = spec.get("embedding_source_columns") or []
col_texto = fuentes[0]["name"] if fuentes else None
print("Clave:", pk, "| Columna de texto:", col_texto, "| Tabla origen:", spec.get("source_table"))

# Búsqueda de prueba
PREGUNTA_PRUEBA = "¿qué ejercicios ayudan con la espalda?"   # cámbiala por algo de tu tema
res = idx.similarity_search(query_text=PREGUNTA_PRUEBA, columns=[pk, col_texto], num_results=3)
for fila in res["result"]["data_array"]:
    print("-" * 60)
    print(fila)

# COMMAND ----------

from mlflow.deployments import get_deploy_client

cliente = get_deploy_client("databricks")
for ep in cliente.list_endpoints():
    if "chat" in str(ep.get("task", "")):
        print(ep["name"])

# COMMAND ----------

MODELO = "databricks-meta-llama-3-3-70b-instruct"

def buscar_contexto(pregunta, n=4):
    res = idx.similarity_search(query_text=pregunta, columns=[col_texto], num_results=n)
    filas = res.get("result", {}).get("data_array", [])
    return [f[0] for f in filas]

def preguntar(pregunta):
    # 1) Retrieval: buscar los fragmentos más parecidos
    fragmentos = buscar_contexto(pregunta)
    contexto = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(fragmentos))

    # 2) Generation: el modelo responde usando solo ese contexto
    mensajes = [
        {"role": "system", "content": (
            "Eres un asistente que responde en español usando SOLO la información del contexto. "
            "Si el contexto no tiene la respuesta, di que no tienes esa información. "
            "Indica entre corchetes qué fragmento usaste, por ejemplo [1].")},
        {"role": "user", "content": f"Contexto:\n{contexto}\n\nPregunta: {pregunta}"},
    ]
    r = cliente.predict(endpoint=MODELO, inputs={"messages": mensajes, "max_tokens": 500, "temperature": 0.2})

    contenido = r["choices"][0]["message"]["content"]
    if isinstance(contenido, list):   # algunos modelos devuelven partes (razonamiento + texto)
        contenido = "".join(p.get("text", "") for p in contenido if p.get("type") == "text")
    return contenido, fragmentos

respuesta, fuentes_usadas = preguntar(PREGUNTA_PRUEBA)
print("RESPUESTA:\n", respuesta)
print("\nFRAGMENTOS USADOS:")
for i, t in enumerate(fuentes_usadas, 1):
    print(f"[{i}]", str(t)[:200], "...")

# COMMAND ----------

for p in ["pregunta 1 de tu tema", "pregunta 2", "algo que NO esté en tus documentos"]:
    print("=" * 70, "\nPREGUNTA:", p)
    print(preguntar(p)[0])

# COMMAND ----------

def preguntar(pregunta, n=5):
    ...
    r = ...                      # la llamada al LLM
    contenido = r["choices"][0]["message"]["content"]
    if isinstance(contenido, list):   # algunos modelos devuelven partes (razonamiento + texto)
        contenido = "".join(p.get("text", "") for p in contenido if p.get("type") == "text")
    return contenido, fragmentos

# COMMAND ----------

from databricks.ai_search.client import VectorSearchClient

VS_ENDPOINT = "cuerpolibre_vs"
INDICE = "workspace.cuerpolibre.chat_vs_index"

vsc = VectorSearchClient(disable_notice=True)
idx = vsc.get_index(VS_ENDPOINT, INDICE)

estado = idx.describe().get("status", {})
print("Listo:", estado.get("ready"), "| Filas indexadas:", estado.get("indexed_row_count"))

# COMMAND ----------

# MAGIC %pip install databricks-ai-search "idna==3.11"
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

def probar(pregunta, n=5):
    r = idx.similarity_search(query_text=pregunta,
                              columns=["titulo", "pagina", "texto"], num_results=n)
    filas = r.get("result", {}).get("data_array", [])
    print(f"\n### {pregunta}  ({len(filas)} resultados)")
    for fila in filas:
        print(f"[{fila[0]}, p. {fila[1]}]  score={fila[-1]:.3f}\n   {fila[2][:200]}…\n")

probar("¿Qué es la performatividad de género según Judith Butler?")
probar("¿Qué es el feminismo decolonial?")
probar("¿Cómo se manifiesta el racismo estructural en Colombia?")