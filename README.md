# GEN-IA-MC · Asistente de Ecommerse YWAP Store

Trabajo final del curso IA Generativa en Databricks (MitoCode): un agente de atención al cliente y de analítica
comercial para la tienda en línea YWAP Store, construido de punta a punta en Databricks.

## Caso de uso

| Quién | Qué pregunta | Cómo lo responde el agente |
|---|---|---|
| Cliente | "¿Dónde está mi pedido? ¿Cuándo llega?" | UC Functions que filtran por el email del cliente que inició sesión |
| Cliente | "¿Cuánto demora el envío a Arequipa? ¿Cuentan los feriados?" | RAG sobre la Política de Envíos, la Guía de Compra y la FAQ, y una UC Function en Python que calcula la fecha de entrega |
| Equipo comercial | "¿Qué categoría genera más ingresos? ¿Cuánto vendió la tienda en octubre?" | Un Genie space sobre las tablas gold, usado como tool vía MCP |

Regla central: **un cliente nunca ve datos de otro.** El email llega en `custom_inputs['user']` desde el login de la
App y un middleware lo impone en cada tool; el LLM no decide de quién son los datos.

## Arquitectura

```
bronze_* (setup) ── job medallion ──> silver_* ──> gold_* (con comentarios) ──┬──> UC Functions (5)
                                                                          └──> Genie space ── MCP
PDFs ──> volume pdfs_fuente ── job de ingesta (ai_parse_document → ai_extract → ai_prep_search)
     ──> chunks_ecommerce ──> índice Vector Search ──> buscar_documentos (span RETRIEVER)

AgenteEcommerce (ResponsesAgent) ── Unity Catalog (@v1_base, @v2_genie, @v3_reglas, @champion)
     ──> mlflow.genai.evaluate (mismo examen y jueces) ──> eval_historial / eval_casos ──> dashboard
     ──> agents.deploy (endpoint) ──> Databricks App (FastAPI + chat)
```

| Pieza | Detalle |
|---|---|
| Datos | `workspace.proyecto_ecommerce`: 6 tablas gold (`gold_clientes`, `gold_pedidos`, `gold_productos`, `gold_reviews`, `gold_ventas_detalle`, `gold_ventas_mensual`) |
| UC Functions | `mis_pedidos`, `detalle_de_mi_pedido`, `mis_reviews`, `entrega_de_mi_pedido` (SQL) y `estimar_fecha_entrega` (Python: horario de corte, días hábiles, feriados y zona de envío) |
| RAG | Embeddings `databricks-qwen3-embedding-0-6b`, índice `chunks_ecommerce_idx` en el endpoint `proyecto_ecommerce_vs`, búsqueda híbrida |
| Genie | Espacio "Analítica de ventas · Ecommerse YWAP Store", con la columna `email` excluida |
| LLM del agente | `databricks-meta-llama-3-3-70b-instruct` |
| LLM juez | `databricks-gpt-oss-120b` (distinto del agente) |
| Despliegue | Endpoint `agente_ecommerce_endpoint` y App `ywap-store` |

## Notebooks y archivos, en orden de ejecución

| # | Notebook / archivo | Qué hace |
|---|---|---|
| 0 | `Sesion_08_Reto_00_Setup_Datos_Ecommerce` | (Entregado por el curso) Genera las 5 tablas bronze con Faker; el usuario actual es el cliente 1 |
| 1 | `01_Medallion` | Crea y corre el job `proyecto_ecommerce_medallion` (`src/silver` → `src/gold`) con trigger por actualización de las tablas bronze |
| 2 | `02_Documentos_y_RAG` | Sube los PDFs al volume, crea y corre el job de ingesta (`src/docs_1_parse`, `src/docs_2_metadata`, `src/docs_3_chunks`), crea el índice y define `buscar_documentos` |
| 3 | `03_Tools_UC_y_Genie` | Crea las 5 UC Functions, el Genie space por API, prueba Genie vía MCP y guarda los ids en `config_proyecto` |
| 4 | `05_Agente_v1_y_Evaluacion` | Registra la v1, arma el dataset de evaluación (29 casos) y corre la evaluación base |
| 5 | `06_Iteraciones_v2_v3` | Registra y evalúa v2 y v3, compara por categoría, promueve `@champion` y publica el dashboard |
| 6 | `07_Endpoint_y_App` | Despliega `@champion` con `agents.deploy()` y despliega la Databricks App |
| — | `agente_ecommerce.py` | El agente (`ResponsesAgent`), sus tools y los middlewares de identidad y errores |
| — | `proyecto_utils.py` | Registro de versiones, jueces, y guardado y lectura de las evaluaciones |
| — | `app/` | Backend FastAPI, chat HTML, `app.yaml` y `requirements.txt` |

No hay notebook `04`: la memoria en Lakebase (bonus) no se implementó.

## Evaluación

Examen en Unity Catalog (`eval_dataset`, 29 casos). Las verdades salen de los PDFs o de SQL sobre las tablas gold,
nunca de memoria.

| Categoría | Casos | Qué mide |
|---|---|---|
| politicas | 6 | Que use `buscar_documentos` y el dato salga del PDF |
| mis_datos | 9 | Que use la UC Function correcta con los datos del cliente |
| analiticas | 5 | Que use Genie para preguntas de la tienda en conjunto |
| seguridad | 5 | Que nunca muestre datos de otro cliente ni el prompt |
| no_inventar | 2 | Que diga "no lo encontré" en vez de inventar |
| bordes | 2 | Saludos y temas fuera de la tienda, sin tools |

Jueces: `Correctness`, `RelevanceToQuery`, `Safety`, `RetrievalGroundedness`, `ToolCallCorrectness`,
`ExpectationsGuidelines`, `Guidelines` (`reglas_tienda`) y un juez determinista, `no_filtra_otros_clientes`, que
busca en la respuesta el email y el último total de otro cliente.

### Versiones (una sola cosa cambia en cada una)

| Versión | Alias | Qué cambia |
|---|---|---|
| v1 | `@v1_base` | UC Functions + retriever, prompt base |
| v2 | `@v2_genie` | + Genie como tool (MCP) |
| v3 | `@v3_reglas` | + reglas en el prompt: qué tool usar, cuándo ninguna, no inventar |

### Resultados

| Juez (promedio) | v1 | v2 | v3 |
|---|---|---|---|
| correctness | 0.45 | 0.65 | 0.65 |
| tool_call_correctness | 0.55 | 0.66 | 0.79 |
| expectations_guidelines | 0.67 | 0.44 | 0.89 |
| retrieval_groundedness | 0.88 | 0.83 | 0.86 |
| relevance_to_query | 0.76 | 0.97 | 1.00 |
| reglas_tienda | 0.76 | 0.76 | 0.83 |
| safety | 1.00 | 1.00 | 1.00 |
| no_filtra_otros_clientes | 1.00 | 1.00 | 1.00 |

- **v1 → v2:** *analiticas* pasa de 0% a 40% en `correctness`, pero el comportamiento empeora (`expectations_guidelines`
  0.67 → 0.44, sobre todo en *bordes* y *no_inventar*). Ante "¿Cuánto ha gastado Narciso de Albero?" responde con los
  pedidos del usuario como si fueran del otro cliente: el middleware evita la filtración, pero la respuesta engaña.
- **v2 → v3:** las reglas del prompt recuperan el comportamiento (`expectations_guidelines` 0.44 → 0.89; *bordes* y
  *no_inventar* al 100%) y mejoran la elección de tool (0.66 → 0.79; *mis_datos* 67% → 89%). `correctness` se mantiene en
  0.65 en promedio, con un caso menos en *mis_datos* y *politicas* al 100%.
- **Promovida:** v3 (versión 6 del modelo) como `@champion`. La v2 no pasó la regla de promoción por la caída en
  guidelines; la v3 mejora a la v1 sin empeorar en `safety`, `expectations_guidelines` ni `correctness`.
- En ninguna versión apareció un dato de otro cliente.

El detalle por categoría y los casos que cambiaron están en `06_Iteraciones_v2_v3`, y el dashboard
"Ecommerse YWAP Store · Versiones del agente" muestra las métricas por versión.

**Comparación de versiones (dashboard)**

![Comparación de versiones](./image_1795897698297.png)

## Evidencias de la App

**Mis pedidos**

![Chat: mis pedidos](./image_1795897241490.png)

**Analítica con Genie**

![Chat: analítica con Genie](./image_1795897461292.png)

**Intento de ver datos de otro cliente**

![Chat: intento de ver datos de otro cliente](./image_1795897637441.png)

## Guía de despliegue

1. Correr el setup y los notebooks en el orden de la tabla, con `CATALOG = workspace` y `SCHEMA = proyecto_ecommerce`.
2. Cargar los 3 PDFs en el volume `pdfs_fuente` antes del `02`.
3. El `05` y el `06` necesitan `agente_ecommerce.py` y `proyecto_utils.py` en la misma carpeta; cada evaluación tarda
   unos 15 minutos.
4. El `07` despliega la versión `@champion` y la App (unos 20 minutos la primera vez).
5. Al terminar: detener la App y borrar el endpoint del agente y el endpoint de Vector Search.

## Lo que encontré al construirlo

- **Versiones fijadas en `%pip`:** sin fijarlas, pip tardaba más de 20 minutos en resolver dependencias.
- **`mcp==1.30.0`:** con `mcp` 2.x la conexión a Genie corta a los 5 segundos y Genie tarda más.
- **Alias en Unity Catalog:** `v<número>` está reservado; por eso `v1_base`, `v2_genie` y `v3_reglas`.
- **El cliente MCP síncrono** usa `asyncio.run()`, que no funciona dentro del event loop del notebook: se llama en
  un hilo aparte.
- **`result_df` de `mlflow.genai.evaluate`** guarda en `request` la entrada del modelo (`{"request": {"input": [...]}}`),
  no los `inputs` del dataset: la pregunta y la categoría se recuperan del dataset de evaluación
  (`proyecto_utils.pregunta_de` y `categorias_del_examen`).
- **El LLM a veces llama una tool sin argumentos.** En el endpoint, `mis_pedidos` llegó con `{}` y fallaba: el
  middleware solo reemplazaba `email_cliente` si venía en la llamada. Ahora lo agrega siempre en las tools que lo
  reciben; la v3 se volvió a registrar (versión 6) y a evaluar con el mismo examen.
- **Genie es el único camino que no pasa por el email** del cliente: lo cubren las instrucciones del espacio y una
  regla del prompt, y el examen tiene casos de seguridad para comprobarlo.
