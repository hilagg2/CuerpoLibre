# Databricks notebook source
# MAGIC %pip install "mlflow>=3.1" databricks-sdk "idna==3.11"
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import mlflow
from mlflow import MlflowClient
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput

mlflow.set_registry_uri("databricks-uc")
MODELO = "workspace.cuerpolibre.chat_agent"
version = MlflowClient().get_model_version_by_alias(MODELO, "champion").version

w = WorkspaceClient()
w.serving_endpoints.create_and_wait(
    name="cuerpolibre_endpoint",
    config=EndpointCoreConfigInput.from_dict({"served_entities": [{
        "entity_name": MODELO, "entity_version": str(version),
        "workload_size": "Small", "scale_to_zero_enabled": True}]}),
)
print("Endpoint listo con la versión", version)

# COMMAND ----------

from databricks.sdk import WorkspaceClient
w = WorkspaceClient()

def preguntar_endpoint(pregunta):
    resp = w.api_client.do("POST", "/serving-endpoints/cuerpolibre_endpoint/invocations",
                           body={"input": [{"role": "user", "content": pregunta}]})
    for item in resp.get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") == "output_text":
                    return c.get("text", "")
    return resp   # si no encuentra texto, muestra todo para revisar

for p in ["¿Qué es el feminismo decolonial?",
          "¿Qué brechas de género muestra el informe sobre Colombia en el mercado laboral?",
          "¿Cuál es la mejor receta de arepas?"]:
    print("PREGUNTA:", p, "\n", preguntar_endpoint(p), "\n", "-" * 80)