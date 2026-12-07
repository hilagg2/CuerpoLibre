# Databricks notebook source
CAT = "workspace.cuerpolibre"
RUTA = "/Volumes/workspace/cuerpolibre/fuentes"

archivos = [f.name for f in dbutils.fs.ls(RUTA) if f.name.lower().endswith((".pdf", ".docx"))]
filas = [(a, None, None, None, None) for a in archivos]
spark.createDataFrame(filas, "archivo string, titulo string, autor string, url string, licencia string") \
     .write.mode("overwrite").saveAsTable(f"{CAT}.catalogo_fuentes")
print(len(archivos), "archivos registrados")

# COMMAND ----------

# MAGIC %sql
# MAGIC UPDATE workspace.cuerpolibre.catalogo_fuentes
# MAGIC SET titulo = 'Feminismos negros', autor = 'Autora / revista', url = 'https://...', licencia = 'Acceso abierto / CC BY'
# MAGIC WHERE archivo = 'Feminismos negros-TdS.pdf';

# COMMAND ----------

# MAGIC %pip install pypdf python-docx langchain-text-splitters
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %sql
# MAGIC UPDATE workspace.cuerpolibre.catalogo_fuentes
# MAGIC SET titulo = trim(regexp_replace(regexp_replace(archivo, '\\.(pdf|docx)$', ''), '[_+-]|\\(1\\)', ' '))
# MAGIC WHERE titulo IS NULL;
# MAGIC
# MAGIC SELECT archivo, titulo FROM workspace.cuerpolibre.catalogo_fuentes ORDER BY archivo;

# COMMAND ----------

# MAGIC %sql
# MAGIC UPDATE workspace.cuerpolibre.catalogo_fuentes
# MAGIC SET titulo = 'Título real del artículo', autor = '...', url = 'https://...', licencia = '...'
# MAGIC WHERE archivo = 'rsaap.18.1.n1.pdf';
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC UPDATE workspace.cuerpolibre.catalogo_fuentes
# MAGIC SET titulo = trim(regexp_replace(regexp_replace(archivo, '\\.(pdf|docx)$', ''), '[_+-]|\\(1\\)', ' '))
# MAGIC WHERE titulo IS NULL;
# MAGIC
# MAGIC SELECT archivo, titulo FROM workspace.cuerpolibre.catalogo_fuentes ORDER BY archivo;