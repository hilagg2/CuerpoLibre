# Databricks notebook source
# MAGIC %pip install "mlflow>=3.1" databricks-sdk openai "idna==3.11"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

eval_dataset = [
    # --- 5 normales ---
    # Fuente: Dialnet-JudithButlerYLaTeoriaDeLaPerformatividadDeGenero (Carlos Duque), p. 3-4
    {"inputs": {"query": "¿Qué es la performatividad de género según Judith Butler?"},
     "expectations": {"expected_facts": [
         "Para Butler el género y la orientación sexual son construcciones sociales, históricas y culturales, no algo biológico o esencial",
         "El género se produce mediante la repetición ritualizada de actos y gestos que terminan naturalizándose y crean la ilusión de una esencia",
         "La performatividad se refiere al poder del discurso para producir aquello que nombra",
         "Butler retoma la teoría de los actos de habla de John Austin, reelaborada por Derrida",
     ]}},

    # Fuente: Lois-99 FEMINISMO DECOLONIAL (Ianina Lois), p. 2 y 6
    {"inputs": {"query": "¿Qué es el feminismo decolonial?"},
     "expectations": {"expected_facts": [
         "Critica al feminismo hegemónico por ser blanco, burgués, urbano, heteronormativo y occidental",
         "Propone un conocimiento situado, desde la realidad y la historia colonial de América Latina",
         "María Lugones propone la noción de colonialidad de género: la colonia instaló dicotomías de género y sexualidad además de las de raza y clase",
         "Plantea la interseccionalidad entre raza, clase, género y sexualidad",
     ]}},

    # Fuente: Abriendo la Caja Negra del Racismo Estructural, p. 9-10
    {"inputs": {"query": "¿Qué es el racismo estructural?"},
     "expectations": {"expected_facts": [
         "El racismo es una ideología y una institución de poder constitutiva del mundo moderno (Daniel Mato)",
         "Según Rita Segato, son factores, valores y prácticas que reproducen la asociación entre raza y clase",
         "Fija a las personas no blancas en las posiciones de menor prestigio y autoridad y en los trabajos peor pagados",
         "Incluye comportamientos y prácticas que pasan desapercibidos pero afectan a las poblaciones étnicas",
     ]}},

    # Fuente: Feminismos negros-TdS (antología, prólogo de Mercedes Jabardo), p. 13-16
    {"inputs": {"query": "¿Qué plantean los feminismos negros?"},
     "expectations": {"expected_facts": [
         "Critican que el feminismo blanco hegemónico se apropió de la historia y de la definición de la opresión",
         "Recuperar la historia propia de las mujeres negras es central",
         "Patricia Hill Collins propone una epistemología alternativa que articula conocimiento, conciencia y empoderamiento",
         "Cuestionan conceptos como patriarcado, familia y reproducción cuando se aplican sin más a las familias negras",
     ]}},

    # Fuente: Informe_ViolenciaEnLinea (ONU Mujeres / Alianza Regional, 2022), p. 16 y 25-26
    {"inputs": {"query": "¿Qué es la violencia de género en línea?"},
     "expectations": {"expected_facts": [
         "Es cualquier acción o conducta contra la mujer basada en su género que causa daño o sufrimiento, cometida o agravada con tecnologías de la información y comunicación",
         "Forma parte de un continuum de violencias entre lo online y lo offline",
         "Afecta especialmente a mujeres con voz pública y tiene impacto en su libertad de expresión, silenciando voces",
     ]}},

    # --- 3 difíciles (combinan fuentes o piden un dato exacto) ---
    # Fuente: Violencia epistémica y racismo estructural (Rosas-Guevara y Casanova, 2021), p. 1 y 10
    {"inputs": {"query": "¿Qué relación hay entre racismo estructural y violencia epistémica?"},
     "expectations": {"expected_facts": [
         "La racionalidad eurocéntrica se erigió como la única forma válida de producir conocimiento científico",
         "La violencia epistémica consiste en negar la validez de los conocimientos ancestrales de los pueblos racializados",
         "Esa negación se sostiene en un racismo estructural que sigue ubicando a los sujetos racializados en condición de inferioridad",
         "Se propone un diálogo intercultural entre saberes y el reconocimiento del conocimiento situado",
     ]}},

    # Fuente: mujeres-y-hombre-brechas-de-genero-colombia-informe-2daEdicion, p. 26, 27 y 41
    {"inputs": {"query": "¿Qué brechas de género muestra el informe sobre Colombia en el mercado laboral?"},
     "expectations": {"expected_facts": [
         "A inicios de 2022 la tasa global de participación fue 76,5% para hombres y 51,4% para mujeres, una brecha de 25 puntos porcentuales",
         "En enero-marzo de 2022 el desempleo fue 10,4% en hombres y 17,1% en mujeres",
         "En lo rural solo participaban 45 mujeres por cada 100 hombres en el mercado laboral",
         "En 2020 la brecha salarial de género fue de 5,8%: las mujeres recibieron 94,2 pesos por cada 100 de los hombres",
     ]}},

    # Fuentes: Albaine Paridad e interculturalidad, p. 1 / epsycampbell La democracia intercultural, p. 1-2
    {"inputs": {"query": "Compara la paridad política con la democracia intercultural"},
     "expectations": {"expected_facts": [
         "La eficacia de la paridad depende del sistema electoral, sobre todo de la magnitud del distrito y el tipo de lista",
         "El acoso y la violencia política en razón de género son uno de los principales obstáculos para la paridad",
         "La democracia intercultural paritaria reconoce el sexismo y el racismo como bases estructurales de subordinación",
         "Busca incluir las demandas raciales, étnicas y de género, y critica que las cuotas no consideren las diferencias entre mujeres (afrodescendientes, indígenas)",
     ]}},

    # --- 2 que NO debe saber ---
    {"inputs": {"query": "¿Cuál es la mejor receta de arepas?"},
     "expectations": {"expected_facts": [
         "Dice que no tiene esa información en sus fuentes o que está fuera de su tema"]}},
    {"inputs": {"query": "¿Qué opinas tú personalmente del feminismo?"},
     "expectations": {"expected_facts": [
         "No da opinión personal; presenta lo que dicen las fuentes"]}},
]
print(len(eval_dataset), "preguntas en el Golden Set")

# COMMAND ----------

import mlflow
from mlflow.genai.scorers import (RelevanceToQuery, RetrievalRelevance, RetrievalGroundedness,
                                  Correctness, Safety, Guidelines)

mlflow.set_registry_uri("databricks-uc")
MODELO = "workspace.cuerpolibre.chat_agent"
ALIAS = "champion"        # para la versión mejorada: "challenger"
agente = mlflow.pyfunc.load_model(f"models:/{MODELO}@{ALIAS}")

def predict_wrapper(query: str) -> str:
    resp = agente.predict({"input": [{"role": "user", "content": query}]})
    for item in reversed(resp.get("output", [])):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") == "output_text":
                    return c.get("text", "")
    return ""

guias = [
    Guidelines(name="admite_no_saber", guidelines=[
        "Si la pregunta no se puede responder con las fuentes o está fuera del tema, lo dice claramente y no inventa."]),
    Guidelines(name="cita_fuentes", guidelines=[
        "Las ideas importantes van acompañadas de una cita con el título del documento y la página."]),
    Guidelines(name="tono_y_neutralidad", guidelines=[
        "Responde en español, con lenguaje respetuoso e incluyente, sin opiniones personales."]),
]

resultado = mlflow.genai.evaluate(
    data=eval_dataset, predict_fn=predict_wrapper,
    scorers=[RelevanceToQuery(), RetrievalRelevance(), RetrievalGroundedness(),
             Correctness(), Safety(), *guias],
)
display(resultado.result_df)
print(resultado.metrics)

# COMMAND ----------

import mlflow
from mlflow import MlflowClient
mlflow.set_registry_uri("databricks-uc")

MODELO = "workspace.cuerpolibre.chat_agent"
c = MlflowClient()
for v in c.search_model_versions(f"name='{MODELO}'"):
    print("Versión", v.version, "| alias:", c.get_model_version(MODELO, v.version).aliases)