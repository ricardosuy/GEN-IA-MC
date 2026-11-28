# Reto — Asistente de E-commerce (Proyecto Integrador, versión alumno)

Este es el reto final del curso: construir tu propio Proyecto Integrador, con un caso de **e-commerce**, siguiendo
el mismo patrón de punta a punta que ya viste funcionando en el proyecto de referencia (Asistente de RRHH de
Constructora YWAP S.A.C., carpeta `Proyecto/`). Ese proyecto es tu guía: cada pieza que te pedimos aquí tiene su
equivalente funcionando ahí. Cuando tengas dudas de “¿cómo se hace X?”, mira primero cómo lo resolvió ese proyecto.

## El caso: YWAP Store

YWAP Store, la tienda en línea del grupo, quiere un asistente que atienda a sus clientes y le dé al equipo
comercial respuestas sobre el negocio.

| Quién | Qué pregunta | Qué necesita tu agente |
|---|---|---|
| Cliente | “¿Dónde está mi pedido? ¿Cuándo llega?” | UC Functions con **sus** datos |
| Cliente | “¿Puedo devolver lo que compré? ¿Cuánto cuesta el envío a Arequipa?” | Los documentos de la tienda (RAG) y una tool de cálculo |
| Equipo comercial | “¿Qué categoría vendió más en octubre? ¿Qué productos tienen peores reseñas?” | Genie como tool |

Cada cliente solo puede ver **sus** pedidos. **El cliente 1 de los datos eres tú**: el notebook de setup toma tu
email con `current_user()`, así que tu App sabrá quién pregunta.

## Del proyecto de referencia a tu reto

| | Proyecto de referencia (RRHH) | Tu reto (e-commerce) |
|---|---|---|
| Usuario | Colaborador de Constructora YWAP | Cliente de YWAP Store |
| Tus datos | Tú eres el colaborador 1 | Tú eres el cliente 1 |
| Mis datos (UC Functions) | Saldo, asistencia, permisos | Mis pedidos, su estado, mis reseñas |
| Analítica (Genie) | Tardanzas por área, desempeño | Ventas por categoría, productos mejor y peor reseñados |
| Documentos (RAG) | Política de vacaciones, manual del empleado | Envíos, compras y entregas, FAQ |

El reto repite el **patrón**, no el código: tus tablas, tools y casos serán otros, pero la forma es la misma.

## Lo único que te entregamos armado

**`Sesion_08_Reto_00_Setup_Datos_Ecommerce.ipynb`**: genera con Faker (semilla fija) las cinco tablas bronze y las
escribe directo en Unity Catalog (`workspace.proyecto_ecommerce` por defecto).

| Tabla | Contenido |
|---|---|
| `bronze_clientes` | 150 clientes: nombre, email, ciudad, fecha de registro y segmento (Nuevo, Recurrente, VIP) |
| `bronze_productos` | 80 productos: nombre, categoría, precio y stock |
| `bronze_pedidos` | ~900 pedidos: cliente, fecha, estado (pendiente, enviado, entregado, cancelado) y total |
| `bronze_detalle_pedidos` | Cada línea de cada pedido: producto, cantidad y precio unitario |
| `bronze_reviews` | Reseñas de pedidos entregados: puntaje de 1 a 5 y comentario |

**Tus datos son fijos**, para que puedas escribir casos de evaluación verificables: eres un cliente VIP de Lima,
con un pedido **enviado** del 20 de octubre de 2026 que todavía no llega y uno **entregado** del 2 de septiembre
de 2026.

También tienes los documentos del RAG en `pdfs_fuente/`: la Política de Envíos, la Guía de Compra, Entregas y
Servicio, y las preguntas frecuentes de la tienda.

Todo lo demás (medallion, RAG, tools, Genie, agente, evaluación, endpoint y App) lo construyes tú.

## Qué tienes que construir (obligatorio)

1. **Arquitectura medallion**: un job que lleve las 5 tablas `bronze_*` a `silver_*` y `gold_*`. Las tablas gold
   son las que consultan tus tools y Genie: ponles comentarios por tabla y por columna (referencia: `01`).
2. **RAG**: tus PDFs en un volume y un índice de Vector Search. Puedes usar tu propia estrategia de chunking o las
   AI Functions nativas (`ai_parse_document` → `ai_extract` → `ai_prep_search`). El retriever tiene que devolver
   documentos con `page_content` y `doc_uri`, para que los jueces de retrieval puedan leerlos (referencia: `02`).
3. **Al menos 3 UC Functions**, una de ellas en **Python**, que resuelvan algo real con los datos del cliente que
   pregunta: el estado de sus pedidos, sus reseñas, un costo de envío o una fecha estimada de entrega. La tool en
   Python tiene que justificar por qué no es un `SELECT`: una regla de negocio o un cálculo (referencia: `03`).
4. **Un Genie space** sobre tus tablas gold, usado como **tool del agente** vía MCP (referencia: `03`).
5. **El agente**, con la interfaz **`ResponsesAgent`** de MLflow. El cliente llega en `custom_inputs`, nunca lo
   decide el LLM: un cliente jamás tiene que ver los pedidos de otro. Un buen system prompt también se evalúa: que
   el agente sepa cuándo usar cada tool y cuándo no inventar información (referencia: `05`).
6. **Un dataset de evaluación** en Unity Catalog (`mlflow.genai.datasets`) con `expected_facts` copiados de tus
   PDFs o calculados con SQL, y `expected_tool_calls` donde corresponda. No escribas la verdad de memoria
   (referencia: `05`).
7. **Al menos dos versiones del agente**, evaluadas con el mismo examen y los mismos jueces, y comparadas por
   categoría. Explica qué cambiaste entre versiones y qué mejoró, con la evidencia (referencia: `06`).
8. **El endpoint** (`agents.deploy()`) y una **Databricks App** que lo consulte con tu usuario. Puedes partir de la
   App del proyecto de referencia (`app/`) y adaptarla a tu caso (referencia: `07`).

## Bonus (suman puntos, no restan)

- **Memoria de corto plazo en Lakebase**, con `CheckpointSaver` por `thread_id` (referencia: `04` y `06`).
- **Una acción con confirmación humana**: por ejemplo, solicitar un cambio de producto con
  `HumanInTheLoopMiddleware`. Evalúala: nunca tiene que escribir sin confirmación (referencia: `06`).
- **El proyecto como bundle**, con un gate de evaluación (referencia: `09`).

## Cómo se evalúa

| Criterio | Puntos | Qué se mira |
|---|---|---|
| Datos y medallion | 10 | Tablas gold limpias, con comentarios; el job corre |
| RAG | 15 | Índice creado; el retriever devuelve documentos con `doc_uri` |
| Tools | 15 | 3 UC Functions útiles, una en Python, con descripciones claras |
| Genie como tool | 10 | El agente responde preguntas analíticas a través de Genie |
| Agente e identidad | 10 | `ResponsesAgent`; un cliente nunca ve datos de otro |
| Evaluación | 25 | Verdad verificable, dos versiones comparadas, la mejora explicada con evidencia |
| Endpoint y App | 10 | Desplegados y funcionando con tu usuario |
| README y evidencias | 5 | Orden de los notebooks, capturas de la App y de la evaluación |
| **Total** | **100** | |
| Bonus | +5 c/u | Memoria, acción con confirmación, bundle: funcionando y evaluados |

## Antes de empezar: lo que ya resolvió el proyecto de referencia

Estos problemas aparecieron al construir el proyecto de RRHH. Te ahorran horas:

- **Fija las versiones en el `%pip`**, las mismas del proyecto de referencia. Sin versiones fijas, pip puede tardar
  más de 20 minutos en resolver dependencias.
- **Genie vía MCP**: usa `mcp==1.30.0`. Con `mcp` 2.x la conexión tiene un timeout de 5 segundos y Genie tarda
  unos 20.
- **Alias en Unity Catalog**: el formato `v<número>` está reservado; usa nombres como `v1_base` o `v2_genie`.
- **Registra el agente siempre desde Databricks**, no desde tu computadora: si lo registras desde una máquina
  local con Windows, el endpoint no puede abrir el archivo del agente.
- **Si usas Lakebase**: el endpoint necesita un service principal propio con su secret en un secret scope, y el
  pool de la memoria tiene que probar cada conexión antes de usarla (Lakebase se suspende y corta las conexiones).

## Qué tiene que tener tu `README.md`

- La descripción de tu caso de uso: qué resuelve tu agente y para quién.
- La descripción de cada uno de tus notebooks y archivos: qué hace cada uno y en qué orden se corren.
- Evidencia de que la **Databricks App** funciona: capturas del chat con al menos dos intercambios reales.
- Evidencia de tu **evaluación**: la comparación de tus versiones (métricas, tabla de resultados o dashboard) y
  qué cambió entre una y otra.

El README del proyecto de referencia es un buen modelo: qué resuelve, arquitectura, guía de despliegue y lo que
encontraste al construirlo.

## Entrega

- **Fecha máxima: 30 de noviembre.**
- Envía un correo a **cursos@mitocodenetwork.com** con:
  - Tus datos de alumno.
  - El enlace a tu repositorio, con el `README.md` ya armado y las evidencias.
- Cualquier consulta antes de esa fecha: por Discord, escribiendo directo, o por soporte de MitoCode.
- Al terminar, **detén la App y borra el endpoint y el endpoint de Vector Search**: son los recursos que más
  consumen de tu trial.
