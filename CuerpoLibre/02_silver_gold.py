# Databricks notebook source
# MAGIC %pip install pypdf python-docx langchain-text-splitters
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import os
from pypdf import PdfReader
from docx import Document

CAT = "workspace.cuerpolibre"
RUTA = "/Volumes/workspace/cuerpolibre/fuentes"


paginas, sin_texto = [], []
for archivo in sorted(os.listdir(RUTA)):
   
    ruta = f"{RUTA}/{archivo}"
    if archivo.lower().endswith(".pdf"):
        textos = [(n, (p.extract_text() or "").strip()) for n, p in enumerate(PdfReader(ruta).pages, 1)]
    elif archivo.lower().endswith(".docx"):
        parrafos = [p.text.strip() for p in Document(ruta).paragraphs if p.text.strip()]
        textos = [(i // 15 + 1, "\n".join(parrafos[i:i + 15])) for i in range(0, len(parrafos), 15)]
    else:
        continue
    textos = [(n, t) for n, t in textos if len(t) > 50]
    if not textos:
        sin_texto.append(archivo)
    paginas += [(archivo, n, t) for n, t in textos]

spark.createDataFrame(paginas, "archivo string, pagina int, texto string") \
     .write.mode("overwrite").saveAsTable(f"{CAT}.silver_paginas")
print(len(paginas), "páginas con texto")
print("Sin texto (escaneados, revisar):", sin_texto)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT archivo, count(*) AS paginas, sum(length(texto)) AS caracteres
# MAGIC FROM workspace.cuerpolibre.silver_paginas GROUP BY archivo ORDER BY caracteres DESC

# COMMAND ----------

from langchain_text_splitters import RecursiveCharacterTextSplitter

CAT = "workspace.cuerpolibre"
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

fragmentos = []
for r in spark.table(f"{CAT}.silver_paginas").collect():
    for i, trozo in enumerate(splitter.split_text(r.texto)):
        fragmentos.append((f"{r.archivo}|p{r.pagina}|{i}", r.archivo, r.pagina, trozo))
df_frag = spark.createDataFrame(fragmentos, "chunk_id string, archivo string, pagina int, texto string")

# Gold = fragmentos + datos de la fuente (título, autor, enlace, licencia)
gold = df_frag.join(spark.table(f"{CAT}.catalogo_fuentes"), on="archivo", how="left") \
              .select("chunk_id", "archivo", "titulo", "autor", "url", "licencia", "pagina", "texto")
gold.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CAT}.gold_fragmentos")
spark.sql(f"ALTER TABLE {CAT}.gold_fragmentos SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
print(gold.count(), "fragmentos en Gold")
print(spark.table(f"{CAT}.gold_fragmentos").columns)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM workspace.cuerpolibre.gold_fragmentos ORDER BY rand() LIMIT 10
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT archivo, count(*) AS fragmentos
# MAGIC FROM workspace.cuerpolibre.gold_fragmentos
# MAGIC WHERE titulo IS NULL
# MAGIC GROUP BY archivo