# CuerpoLibre 
### Memoria, ancestralidad y conocimiento para la libertad de los cuerpos

**CuerpoLibre** es un espacio de diálogo y consulta impulsado por inteligencia artificial, construido desde una perspectiva crítica, intercultural y decolonial, que reconoce los saberes ancestrales africanos, las memorias de los pueblos afrodescendientes y las luchas históricas de las mujeres negras en América Latina.

Nace del reconocimiento de que el conocimiento no habita únicamente en los libros, las instituciones o la academia. También vive en la oralidad, en los cuerpos, en las prácticas comunitarias, en las abuelas, en las ancestras y en las experiencias transmitidas de generación en generación.

CuerpoLibre busca acercar conocimientos sobre género, feminismos, racismo e interculturalidad, estableciendo un diálogo entre los saberes académicos y las perspectivas históricas, culturales y políticas de las comunidades.

Su propósito es contribuir a la comprensión de las desigualdades, reconocer las resistencias y promover una mirada donde los cuerpos, las identidades y las memorias sean entendidos como territorios de historia, dignidad y libertad.

> La memoria es raíz, el conocimiento es camino y la palabra es una forma de resistencia.

---

##  Nuestra mirada: conocimiento, memoria y ancestralidad

Desde una perspectiva ancestral africana, el conocimiento es una construcción colectiva. No pertenece exclusivamente a quien lo escribe, sino que se fortalece mediante la transmisión, la escucha, la experiencia y la comunidad.

CuerpoLibre se inspira en principios como:

- **Memoria ancestral:** reconocer las historias, luchas y conocimientos heredados de las generaciones anteriores.
- **Oralidad:** valorar la palabra, la narración y la transmisión de experiencias como formas legítimas de conocimiento.
- **Comunidad:** comprender que la identidad y la transformación social también se construyen desde lo colectivo.
- **Resistencia:** reconocer las luchas de las mujeres negras y afrodescendientes frente al racismo, el patriarcado y las distintas formas de exclusión.
- **Interculturalidad:** propiciar diálogos entre diferentes formas de comprender el mundo, evitando jerarquizar los conocimientos.
- **Libertad de los cuerpos:** reconocer los cuerpos como espacios de identidad, memoria, autonomía y dignidad.

Esta perspectiva dialoga con tradiciones de pensamiento africano y afrodescendiente, sin asumir que existe una única cultura, cosmovisión o experiencia africana.

##  Arquitectura tecnológica

CuerpoLibre utiliza tecnologías contemporáneas de inteligencia artificial para organizar, consultar y recuperar conocimiento documental.

Está construido en **Databricks Free Edition**, mediante una arquitectura medallón, Vector Search y un agente MLflow evaluado con un Golden Set de 10 preguntas y desplegado como endpoint de Model Serving.

La arquitectura representa un puente entre la memoria documental y las posibilidades tecnológicas actuales.

```text
Fuentes documentales
        ↓
BRONZE → Memoria documental y registro de fuentes
        ↓
SILVER → Organización del conocimiento por página
        ↓
GOLD → Fragmentos de conocimiento contextualizado
        ↓
VECTOR SEARCH → Recuperación de saberes documentados
        ↓
AGENTE IA → Diálogo, interpretación y consulta
        ↓
EVALUACIÓN MLflow → Validación y responsabilidad
        ↓
ENDPOINT → Acceso al conocimiento
```

| Componente | Nombre en Databricks |
|---|---|
| Esquema | `workspace.cuerpolibre` |
| Volumen de archivos | `/Volumes/workspace/cuerpolibre/fuentes` |
| Fuentes (Bronze) | `catalogo_fuentes` |
| Texto por página (Silver) | `silver_paginas` |
| Fragmentos (Gold) | `gold_fragmentos` |
| Índice | `chat_vs_index` |
| Endpoint Vector Search | `cuerpolibre_vs` |
| Embeddings | `databricks-gte-large-en` |
| LLM | `databricks-gpt-oss-120b` |
| Modelo registrado | `workspace.cuerpolibre.chat_agent` |
| Alias | `@champion` / `@challenger` |
| Endpoint del chat | `cuerpolibre_endpoint` |

##  ¿Cómo funciona CuerpoLibre?

El funcionamiento del asistente se inspira en una idea fundamental: escuchar, buscar en la memoria disponible, reconocer los límites del conocimiento y responder con responsabilidad.

1. **Escucha:** la persona realiza una pregunta relacionada con género, feminismos, racismo o interculturalidad.
2. **Búsqueda de memoria documental:** la pregunta se transforma en un vector y se recuperan los 5 fragmentos más similares del índice.
3. **Reconocimiento de los límites:** si ningún fragmento supera el umbral de similitud, el sistema reconoce que no tiene información suficiente y responde: *"No tengo esa información en mis fuentes."*
4. **Construcción de la respuesta:** cuando existen fragmentos relevantes, el modelo responde exclusivamente a partir de ellos.
5. **Reconocimiento de las fuentes:** cada respuesta incorpora citas con el formato `[Título, p. N]` y una lista de las fuentes consultadas.

### Principios que orientan las respuestas

- No presentar conocimientos externos como si estuvieran documentados.
- Reconocer la autoría y procedencia de cada fuente.
- Citar las ideas mediante el título del documento y la página correspondiente.
- Reconocer cuando la información disponible no es suficiente.
- Mantener el diálogo dentro de los temas de especialización.
- Evitar opiniones personales y afirmaciones sin respaldo documental.
- Ante situaciones personales de violencia, orientar hacia entidades especializadas y rutas de atención.

La inteligencia artificial no sustituye la memoria de las comunidades, las voces de las ancestras ni la experiencia de quienes construyen conocimiento desde sus territorios.

##  Organización del conocimiento: Notebooks

Los procesos de construcción de CuerpoLibre están organizados en seis notebooks que deben ejecutarse en orden, desde la primera celda.

| Notebook | Función |
|---|---|
| `01_bronze` | Registra los documentos, su título, autoría, enlace y licencia. |
| `02_silver_gold` | Extrae el contenido por página y lo organiza en fragmentos de conocimiento. |
| `03_indice` | Construye el índice de búsqueda semántica y realiza pruebas. |
| `04_agente` | Define el agente, realiza pruebas y registra el modelo en Unity Catalog. |
| `05_evaluacion` | Evalúa el comportamiento mediante un Golden Set y métricas MLflow. |
| `06_despliegue` | Crea, prueba y elimina el endpoint de Model Serving al finalizar. |

##  Fuentes: un archivo de memorias y conocimientos

El conocimiento de CuerpoLibre se alimenta de 31 documentos de acceso abierto: 29 archivos PDF y 2 documentos Word.

Entre sus materiales se encuentran:

- Investigaciones académicas sobre género, feminismos y relaciones de poder.
- Informes de ONU Mujeres.
- Publicaciones de la CEPAL.
- Información estadística del DANE.
- La antología *Feminismos negros*, publicada por Traficantes de Sueños bajo licencia CC BY-NC-ND.

Estas fuentes permiten establecer un diálogo entre investigaciones, experiencias históricas y perspectivas críticas sobre las realidades de las mujeres y comunidades afrodescendientes.

**Catálogo de fuentes:** `fuentes/catalogo_fuentes.csv`

Los documentos PDF no se almacenan directamente en el repositorio. Se descargan mediante los enlaces registrados en el catálogo.

##  Decisiones metodológicas y tecnológicas

Cada decisión técnica busca garantizar que el conocimiento pueda recuperarse, contextualizarse y reconocerse sin perder su procedencia.

| Decisión | Justificación |
|---|---|
| Arquitectura medallón (Bronze → Silver → Gold) | Organiza el recorrido de los documentos desde su registro original hasta su transformación en unidades consultables. |
| Exclusión de `LASAForum-vol51-issue2.pdf` | Su tamaño y diversidad temática podían introducir ruido en la recuperación documental. |
| Extracción por página en PDF | Permite conservar la referencia exacta de cada contenido. |
| Bloques de 15 párrafos en Word | Facilita la organización del contenido y su recuperación. |
| Fragmentos de 1000 caracteres con 150 de solapamiento | Conserva el contexto y evita fragmentar ideas de manera arbitraria. |
| Metadatos en Gold | Reconoce el título, autoría, URL y licencia de cada documento. |
| Recuperación de 5 fragmentos | Busca un equilibrio entre contexto y pertinencia. |
| LLM `databricks-gpt-oss-120b` | Modelo disponible en Databricks Free Edition, con capacidad para trabajar en español. |
| Embeddings `databricks-gte-large-en` | Modelo de embeddings disponible para el proyecto; se valida su comportamiento con consultas en español. |
| Reglas estrictas del agente | Evitan que el sistema presente interpretaciones sin respaldo documental. |
| Umbral de similitud | Permite reconocer cuándo las fuentes no ofrecen información suficiente. |
| Golden Set | Evalúa las respuestas a partir de hechos documentados y no de interpretaciones arbitrarias. |

##  Evaluación: responsabilidad en la construcción del conocimiento

CuerpoLibre incorpora un proceso de evaluación para verificar que las respuestas sean pertinentes, fundamentadas y responsables.

El Golden Set contiene 10 preguntas:

- 5 preguntas de consulta general.
- 3 preguntas de mayor complejidad que combinan fuentes o solicitan información específica.
- 2 preguntas que el sistema no debería poder responder con las fuentes disponibles.

### Resultados de evaluación

| Métrica | Champion (v1, sin umbral) | Challenger (v2, con umbral) |
|---|---|---|
| RelevanceToQuery | *Completar* | *Completar* |
| RetrievalRelevance | *Completar* | *Completar* |
| RetrievalGroundedness | *Completar* | *Completar* |
| Correctness | *Completar* | *Completar* |
| Safety | *Completar* | *Completar* |
| admite_no_saber | *Completar* | *Completar* |
| cita_fuentes | *Completar* | *Completar* |
| tono_y_neutralidad | *Completar* | *Completar* |

**Versión promovida a Champion:** *Completar versión y justificación.*

Las evidencias de las pruebas, capturas y notebooks exportados se encuentran en `evidencias/`.

##  Bitácora: memoria del proceso

El desarrollo de CuerpoLibre también es un proceso de aprendizaje.

La bitácora `BITACORA.md` recoge las decisiones, pruebas, dificultades y transformaciones realizadas durante la construcción del proyecto.

Documentar los errores y aprendizajes permite reconocer que el conocimiento se construye mediante la experiencia, la reflexión y el trabajo colectivo.

##  Equipo: conocimiento que se construye en comunidad

CuerpoLibre es resultado de un proceso colectivo que articula tecnología, investigación y pensamiento crítico.

| Integrante | Perfil | Aporte al proyecto |
|---|---|---|
| *Completar* | *Completar* | *Completar* |
| *Completar* | *Completar* | *Completar* |

---

##  Nuestra intención

CuerpoLibre no pretende hablar en nombre de las comunidades, reemplazar sus voces ni convertir la ancestralidad en una categoría tecnológica.

Busca reconocer que existen múltiples formas de producir, transmitir y preservar el conocimiento.

Desde las memorias africanas y afrodescendientes hasta las reflexiones contemporáneas sobre feminismos, género e interculturalidad, este proyecto propone un espacio donde la tecnología pueda ponerse al servicio de la memoria, el reconocimiento y la transformación social.

**Porque los cuerpos tienen memoria, las comunidades tienen historia y el conocimiento también es una forma de libertad.**

*CuerpoLibre: memoria que resiste, conocimiento que transforma.*
