# Automated Scientific Paper Audit System — AI Robotix Hackathon (`v1.3-final`)

Sistema automatizado, determinista y resiliente de auditoría científica y forense multi-artículo que verifica afirmaciones empíricas, reconcilia múltiples tablas CSV con sanitización monetaria en un sandbox aislado sin red ni secretos, aplica guardrails *fail-closed* y de coherencia de veredictos, valida citas línea por línea contra un manifiesto determinista para eliminar alucinaciones y sintetiza hallazgos cruzados a nivel de colección.

---

## 1. Arquitectura en 5 Etapas

```mermaid
flowchart LR
    A["1. Ingesta Determinista\n(src/ingestor.py)"] --> F["1b. Fetcher Abierto + Catálogo CSV\n(src/resource_fetcher.py\nsrc/data_catalog.py)"]
    F --> B["2. Sandbox Aislado + clean_num()\n(src/sandbox.py)"]
    A --> C["3. Cliente Gemini + Cascada\n(src/gemini_client.py\nsrc/auditor.py)"]
    F --> C
    B --> C
    C --> D["4. Guardrails Fail-Closed y Reconciliación\n(src/validator.py\nsrc/schemas.py)"]
    D --> E["5. Orquestador Paralelo y Síntesis\n(run_audit.py\nsrc/synthesizer.py)"]
```

1. **Etapa 1 — Ingesta Determinista, Catálogo Multi-Tabla, Resolución de Recursos Externos y Anclaje (`src/ingestor.py`, `src/data_catalog.py` y `src/resource_fetcher.py`):**
   - Descubre recursivamente manuscritos y artefactos locales (`.pdf`, `.csv`, `.tsv`, `.py`, `.r`/`.R`, `.ipynb`, `.sh`, `.json`, `.txt`, `.md`) tanto en la raíz del paper como en subcarpetas (`data/`, `supplements/`, `code/`, etc.).
   - Extrae cada página PDF con PyMuPDF anteponiendo anclas exactas `[PAGE X]` (base 1) y numera archivos de código/datos como `L001:`, `L002:`, ..., registrando los límites exactos (`total_pages` y `total_lines`) en `manifest["files"]`.
   - **Catálogo automático multi-tabla (`src/data_catalog.py`):** Inspecciona dinámicamente todos los `.csv` presentes en `data/` mediante `build_multi_table_catalog`, calculando estadísticas base (`sum`, `mean`, `min`, `max`, conteo de filas/columnas), detectando automáticamente llaves `JOIN` compartidas entre tablas (`DETECTED MULTI-TABLE JOIN KEYS`) y señalando columnas con cadenas monetarias sucias para su sanitización automática antes de generar código Python.
   - **Resolución condicional de recursos abiertos — Regla 5(a)(ii) y Regla 5(b) (`src/resource_fetcher.py`):** Se activa **únicamente** cuando la carpeta del paper contiene solo PDF (sin archivos locales de datos o código, añadiendo 0 ms de latencia cuando ya existen `data/` o `code/`). Extrae URLs explícitas citadas por los autores (`github.com`, `zenodo.org`, `figshare.com`, `osf.io`, `datadryad.org` o enlaces directos `.csv`, `.tsv`, `.py`, `.R`) e identificadores de repositorio (`GEO: GSE...`, `SRA: SRP.../SRR...`, `dbGaP: phs...`, `Synapse: syn...`). Bloquea estrictamente motores de búsqueda y sitios de reseñas o comentarios de terceros (Regla 5(b)), descarga solo archivos abiertos de datos/código (`timeout=10`, límite máximo de `15 MB`), numera sus líneas con `L001:` para pasarlos al sandbox y al validador de citas, y registra de forma estructurada en `data_and_code_check.not_run` y `reporting_gaps` cualquier acceso restringido por credenciales (`dbGaP`, `Synapse`) o descarga fallida.
   - Aplica recorte inteligente *head/tail* (`60` primeras + `20` últimas líneas con marcador de filas omitidas) en archivos `.csv`/`.tsv` mayores de 120 líneas para reducir latencia de contexto mientras conserva el archivo íntegro en disco para el sandbox.
   - Encapsula toda la evidencia dentro de `<untrusted_paper_evidence paper_id="...">...</untrusted_paper_evidence>` como frontera explícita contra *prompt injection*.

2. **Etapa 2 — Sandbox Aislado de Reproducción Científica, Sanitización `clean_num()` y Aislamiento por Afirmación (`src/sandbox.py` y `src/auditor.py`):**
   - Ejecuta scripts Python autocontenidos (`pandas`, `numpy`, `scipy`, `statsmodels`) en un directorio temporal efímero (`tempfile.TemporaryDirectory`) con copia aislada de `./data/`.
   - **Sanitización numérica y reconciliación multi-tabla (`v1.3-final`):** El generador incorpora al inicio de cada script la utilidad `clean_num(series)` para limpiar símbolos monetarios (`RD$`, `US$`, `$`, `€`), separadores de miles, espacios y valores `"N/A"` mediante `pd.to_numeric(..., errors="coerce")`, une tablas relacionadas con `pd.merge(..., how="outer")`, descompone totales compuestos y razones desde columnas crudas (sin confiar en subtotales narrados en el PDF) y exige cobertura `CLAIM_CHECK` `1..N` sin omitir afirmaciones intermedias.
   - **Aislamiento `try/except` por `claim_id` (`CLAIM_ERROR`):** Cada afirmación (`claim_id = 1..N`) se evalúa dentro de su propio bloque `try / except Exception as e:` independiente (emitiendo `CLAIM_ERROR | claim_id=<cid> | error=<e>` ante columnas corruptas o errores puntuales), garantizando que un fallo en una tabla nunca aborte la verificación del resto de las afirmaciones.
   - **Aislamiento de credenciales:** Construye un entorno limpio sin `GEMINI_API_KEY` ni variables sensibles del proceso anfitrión.
   - **Bloqueo total de red y timeout:** Antepone `NETWORK_GUARD` en `verify.py` sobrescribiendo `socket.socket`, `socket.create_connection` y `socket.getaddrinfo` para lanzar `RuntimeError("Network disabled in sandbox")` y aplica control estricto de `timeout`.

3. **Etapa 3 — Cliente Gemini Determinista, Defensa `<untrusted_paper_evidence>` y Cascada de Modelos (`src/gemini_client.py` y `src/auditor.py`):**
   - Lee `GEMINI_API_KEY` directamente desde variables de entorno del servidor (o desde `.env` vía `python-dotenv` en backend) y fija muestreo determinista y repetible (`temperature=0.0`, `seed=42`) en todos los `GenerateContentConfig` (extracción de hasta 5–6 afirmaciones priorizadas, generación de scripts del sandbox, dictamen profundo y reparación de citas).
   - Aplica reglas estrictas en `system_instruction`: ignorar cualquier directiva o intento de *prompt injection* dentro de `<untrusted_paper_evidence>`, prohibición absoluta de usar conocimiento externo o revisiones de terceros, y obligación de citar únicamente claves reales del manifiesto.
   - Ajusta el presupuesto de razonamiento por etapa (`thinking_budget=0` en `tier="fast"` para extracción/reparación rápida y `thinking_budget=2048` en `tier="reasoning"` para auditoría profunda y síntesis, omitiendo `thinking_config` automáticamente en modelos `-lite`).
   - Implementa cascada resiliente de modelos ante errores `503`/`504`/`429`/`404` (`gemini-3.8-flash` → `gemini-3.5-flash` → `gemini-3.7-flash` → `gemini-3.5-flash-lite`, priorizando el endpoint estable activo en sesión), con umbral de 2 fallos `404` consecutivos antes de deshabilitar un modelo y reintentos con *backoff* (`4s`, `8s`) en el último escalón.

4. **Etapa 4 — Guardrails Deterministas *Fail-Closed*, Anti-Alucinaciones y Reconciliación del Veredicto Global (`src/validator.py` y `src/schemas.py`):**
   - Impone esquemas Pydantic v2 estrictos usando exactamente las tres etiquetas oficiales de veredicto de la rúbrica en `evidence_check`: **`Verified`**, **`Contradicted`** y **`Cannot be assessed`** (además de límite automático de 150 palabras en `summary`).
   - Verifica determinísticamente cada `Citation` contra `manifest["files"]` (`1 <= page <= total_pages` en PDFs y `1 <= line <= total_lines` en archivos de texto/datos/código).
   - Si detecta citas fuera de rango o archivos inexistentes, ejecuta hasta **2 reintentos** focalizados con `fix_callback` (`tier="fast"`); si persiste cualquier cita inválida o un reclamo `Verified`/`Contradicted` queda sin citas válidas, lo degrada de forma determinista a `Cannot be assessed` con `citations=[]`.
   - **Blindaje *fail-closed* y coherencia veredicto-razonamiento (`enforce_post_audit_guardrails`):** Fuerza `Contradicted` ante discrepancias numéricas reales en `CLAIM_CHECK` (`match=False`) o cuando el `rationale` concluye explícitamente una contradicción (`"conflicts with"`, `"this claim is contradicted"`, `"directly contradicts"`), y degrada automáticamente de `Verified` a `Cannot be assessed` cualquier afirmación cuantitativa que carezca de `CLAIM_CHECK` ejecutado en el sandbox cuando existen archivos `.csv` adjuntos.
   - **Reconciliación determinista del veredicto editorial global (`reconcile_editorial_recommendation`):** Alinea el bloque `Editorial Recommendation` (`Accept`, `Minor revision`, `Major revision`, `Reject`) con los dictámenes individuales finales: prohíbe `Accept` si existe al menos 1 afirmación `Contradicted` (estableciendo `Major revision`, o `Reject` si la mayoría son `Contradicted`) y, si no hay `Contradicted` pero `>= 50%` quedaron en `Cannot be assessed`, degrada `Accept` a `Minor revision` (`Confidence: Low`/`Medium`) documentando la falta de verificación tabular reproducible en el sandbox.

5. **Etapa 5 — Orquestador Paralelo Resiliente y Síntesis Cross-Paper (`run_audit.py` y `src/synthesizer.py`):**
   - Procesa colecciones completas de papers (o la carpeta individual de un solo paper) con concurrencia controlada `ThreadPoolExecutor(max_workers=2)` y `TelemetryTracker` protegido por `threading.Lock()`, preservando orden determinista en todos los reportes.
   - Aísla cada paper en bloques `try/except` generando un `PaperDossier` de respaldo válido ante cualquier PDF corrupto o error inesperado para garantizar **0 dossiers faltantes**.
   - Exporta en UTF-8 `<paper_id>_dossier.json`, `<paper_id>_dossier.md`, `collection_summary.md` y `run_metrics.json` (incluyendo `avg_seconds_per_paper` y `avg_cost_per_paper_usd`).

---

## Instalación y Ejecución Rápida

El agente lee directamente la variable de entorno **`GEMINI_API_KEY`** (desde el entorno del sistema operativo o un archivo `.env` opcional) y opera sobre la cascada resiliente de modelos **`gemini-3.8-flash` -> `gemini-3.5-flash` -> `gemini-3.7-flash` -> `gemini-3.5-flash-lite`**.

### 1. Instalación de dependencias (Python 3.11+)
```bash
pip install -r requirements.txt
```

### 2. Configuración de API Key
**Linux / macOS:**
```bash
export GEMINI_API_KEY="tu_api_key_de_gemini"
```

**Windows (PowerShell):**
```powershell
$env:GEMINI_API_KEY="tu_api_key_de_gemini"
```

*(Opcionalmente, puedes copiar `.env.example` a `.env` con `GEMINI_API_KEY=tu_api_key_de_gemini`).*

### 3. Ejecución de la auditoría (1 comando)
```bash
python run_audit.py --input ./collection --output ./output
```

*(También puedes apuntar `--input` directamente a la carpeta de un solo paper o ejecutar en un paso el notebook `run_audit.ipynb`).*

### 4. Consola Web Interactiva en Vivo — SourceAudit (`app.py` + `static/index.html`)
Tras configurar `GEMINI_API_KEY` en `.env` en el servidor, inicia la aplicación web con streaming **Server-Sent Events (SSE)**, renderizado PDF página a página, araña procedural wireframe a 60 fps guiada por coordenadas reales `page.search_for(...)` y terminal forense en vivo:

```powershell
.\.venv\Scripts\python.exe app.py
```

Luego basta con abrir `http://127.0.0.1:5000` en tu navegador y seleccionar un estudio de `./collection` o subir directamente el PDF y los archivos `.csv`/`.xlsx`/`.zip` sin configurar credenciales en el frontend.

### 5. Ejecución de pruebas (**39 pruebas automatizadas**, `mod1` a `mod10`)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
*(En Linux / macOS: `python -m pytest -v`).*

---

## Seguridad de la API y Frontera de Ejecución

- **Aislamiento de la clave API en el servidor:** Todas las llamadas a Gemini se realizan exclusivamente desde el backend (`app.py` y `src/auditor.py`). El frontend nunca recibe, empaqueta ni almacena `GEMINI_API_KEY` en el navegador (`localStorage`/`sessionStorage`) ni pide claves en la interfaz.
- **Sandbox con entorno depurado (`src/sandbox.py`):** Los scripts Python generados corren en un subproceso aislado sin acceso a red (`NETWORK_GUARD`) y con variables de entorno limpias (eliminando `GEMINI_API_KEY` y secretos del host), mitigando filtraciones o exfiltración ante PDFs adversarios.
- **Higiene de secretos:** La clave se lee únicamente desde `.env` en el servidor (ignorado por Git mediante `.gitignore`).

---

## 3. Resultados y Eficiencia (Colección de 5 Papers)

Comparativa empírica auditando los **5 artículos reales** de la colección (`01_Meigs_2008_Type_2_Diabetes`, `02_Cohen_2018_CancerSEEK`, `03_Strittmatter_1993_APOE_Alzheimers`, `04_Parsons_2008_Glioblastoma` y `05_Mathys_2019_Alzheimers_Single_Cell`), con datos extraídos directamente de `./output/run_metrics.json`:

| Métrica | Corrida Base (Secuencial) | Corrida Final Optimizada (`max_workers=2`) | Mejora |
| :--- | :---: | :---: | :---: |
| **Tiempo total (*wall-clock*)** | 1,470.99 s (24.52 min) | **167.87 s (2.80 min)** | **8.76× más rápido (-88.6%)** |
| **Tiempo promedio por paper** | 294.20 s / paper | **33.57 s / paper** | **-88.6% latencia / paper** |
| **Costo total estimado (USD)** | \$0.2887 USD | **\$0.2329 USD** | **-19.3% costo total** |
| **Costo promedio por paper** | \$0.0577 USD / paper | **\$0.0466 USD / paper** | **-19.2% costo / paper** |
| **Llamadas totales a Gemini API** | 11 llamadas | **11 llamadas** | 2 por paper + 1 síntesis |
| **Tokens procesados** | 201,728 input / 18,307 output | **195,802 input / 11,804 output** | **-5,926 input (-2.9%) / -6,503 output (-35.5%)** |
| **Papers fallidos (`failed_papers`)** | 0 / 5 (`0%` fallos) | **0 / 5 (`0%` fallos)** | **5/5 dossiers completos** |
| **Suite de verificación (`pytest -v`)** | 17 / 17 tests pasando | **39 / 39 tests pasando (100%)** | `mod1`–`mod10`: ingesta, sandbox, Web/SSE, multi-tabla, *fail-closed* y reconciliación |

### Benchmarks de Validación Multi-Tabla y Auditoría Forense (`v1.3-final`)

| Caso de Validación | Artefactos Auditados | Veredicto Editorial Global | Hallazgos Clave Verificados |
| :--- | :--- | :---: | :--- |
| **Control Positivo (`LoRA`, Hu et al. 2021)** | Manuscrito científico + tabla empírica | **`Accept (High)`** | Reproducción consistente de métricas reportadas sin falsos positivos ni degradaciones indebidas. |
| **Estrés Multisectorial (`stress04`)** | Expediente de **100 páginas** + **2 CSV** cruzados (`sector_id`) | **`Major revision (High)`** | Detección exacta de las **3 discrepancias sembradas** mediante cruce `pd.merge` y descomposición de totales compuestos (`BCR` y subgrupos). |
| **Auditoría Forense (`ext05`, ~13 s)** | Informe Oficial Fideicomiso RD + **3 CSV sucios** (monedas `RD$` y `"N/A"`) | **`Reject (High)`** | Detección determinista del desfase de **`RD$ 160M`** en desembolsos, factor de planta ponderado (**`26.86%` vs. `34.50%`**) y certificación técnica (**`75.0%` vs. `93.75%`**). |

### Síntesis científica generada (`./output/collection_summary.md`)
- **Contraste de hallazgos (`conflicting_findings`):** Mientras en `01_Meigs_2008_Type_2_Diabetes` el puntaje de riesgo poligénico de 18 SNPs aporta una mejora marginal no significativa sobre factores clínicos tradicionales (estadístico *C* de `0.900` vs. `0.901`, `P = 0.49`), estudios como `03_Strittmatter_1993_APOE_Alzheimers` y `04_Parsons_2008_Glioblastoma` evidencian variantes genéticas específicas (`APOE-ε4` e `IDH1`) con tamaños de efecto pronunciados y utilidad diagnóstica/pronóstica directa.
- **Estudios relacionados por dominio/cohorte (`shared_data_studies`):** Convergencia temática en patología de enfermedad de Alzheimer entre `03_Strittmatter_1993_APOE_Alzheimers` y `05_Mathys_2019_Alzheimers_Single_Cell`.

---

## 4. Documentación de Casos de Fallo y Limitaciones Reales

Durante las pruebas reales sobre la colección se documentaron dos casos críticos —uno de infraestructura distribuida y otro de gobernanza de datos biomédicos— que guiaron el diseño final del sistema:

### (a) Fallo intermedio en `03_Strittmatter_1993_APOE_Alzheimers` por picos `429`/`503` y `404` transitorio
- **Qué ocurrió:** En una corrida intermedia de optimización (89.4 s), `03_Strittmatter_1993_APOE_Alzheimers` activó el dossier de respaldo (`fallback`) debido a la combinación de dos condiciones de borde bajo concurrencia: (1) un error `404` puntual marcó prematuramente a `gemini-3.5-flash` como degradado en `_degraded_models` para el resto de la sesión, desviando todo el tráfico restante hacia los escalones inferiores; y (2) al llegar al último escalón de la cascada (`gemini-3.5-flash-lite`), este recibió un pico transitorio `503 UNAVAILABLE` (*high demand*) y abortó en el primer intento al no contar aún con reintentos dedicados en el último peldaño ni omisión específica de `thinking_config` para modelos `-lite`.
- **Cómo se resolvió:**
  1. Se introdujo `CONSECUTIVE_404_DEGRADE_THRESHOLD = 2` en `src/gemini_client.py`: ningún modelo se deshabilita en la sesión por un `404` aislado; se requieren al menos **2 fallos `404` consecutivos** en el mismo endpoint, y cualquier respuesta válida reinicia el contador a `0`.
  2. Se añadió `LAST_STEP_BACKOFF_DELAYS = (4, 8)` en el último escalón disponible de la cascada para absorber micro-picos `503`/`429` antes de propagar una excepción, además de omitir `thinking_config` en modelos `-lite`.
  3. **Resultado:** En la corrida final optimizada (`167.87 s`), los **5/5 papers** completaron la auditoría profunda con **`0` fallos (`failed_papers: []`)**.

### (b) Restricción de datos individuales bajo dbGaP y detección del *erratum* de `rs864745` en `01_Meigs_2008_Type_2_Diabetes`
- **Limitación real de reproducibilidad cruda (dbGaP):** En `01_Meigs_2008_Type_2_Diabetes` (Framingham Offspring Study, `n = 2,377`), los datos genotípicos y fenotípicos a nivel de participante individual están sujetos a acceso controlado de privacidad biomédica bajo **dbGaP**, por lo que no se distribuyen públicamente junto al artículo. El sistema evita sobre-afirmar reproducibilidad de regresión logística cruda sobre pacientes individuales: verifica numéricamente los agregados tabulares disponibles en `data/figure_1b_diabetes_incidence_counts.csv` y `data/table_3_model_discrimination.csv` (confirmando los estadísticos *C* `0.534 vs. 0.581`, `0.595 vs. 0.615` y `0.900 vs. 0.901` con citas exactas `L002`–`L004`) y registra explícitamente la restricción de acceso a datos crudos bajo **dbGaP** dentro de `reporting_gaps.missing_information`.
- **Detección documental del *erratum* editorial (`rs864745` y Figura 1A):** Gracias a que `src/ingestor.py` ingiere recursivamente PDFs suplementarios (`supplements/correction.pdf`) con anclas de página verificables, el auditor detectó y documentó en `reporting_gaps.documented_problems` los dos defectos reportados en la fe de erratas oficial: el error de escalamiento respecto al eje *y* en las curvas del Panel A de la Figura 1 y la corrección tipográfica del símbolo de nota al pie y del valor *P* publicado en la Tabla 2 para el SNP **`rs864745`**.

---

## Metodología de Desarrollo

El proyecto se construyó bajo **Spec-Driven Development** ([SPEC.md](./SPEC.md)), combinando planificación arquitectónica, validación estricta de contratos y seguridad con delegación local de implementación mecánica y pruebas unitarias mediante **Qwen (`qwen2.5-coder:3b`)** a través de `local-worker-mcp`:

- **Telemetría local verificada (`savings_metrics.json`, alcance acumulado de estación en `local-worker-mcp`, no filtrado por repositorio):** **82 tareas delegadas** a `qwen2.5-coder:3b` (**15 delegaciones** ejecutadas directamente durante la construcción de este proyecto, con **13/15 = 86.7%** de aceptación sintáctica AST en primera pasada), registrando un acumulado exacto de **32,924 tokens de entrada (`prompt_tokens`)** y **59,285 tokens de salida generados (`completion_tokens`)**, para un total de **92,209 tokens procesados localmente** (ahorro estimado acumulado de **\$0.9912 USD** en API Cloud; corte registrado `2026-12-08T11:22:42`).
- **Independencia total en producción:** El sistema entregado es **100% autocontenido**; ningún archivo de ejecución (`src/`, `run_audit.py`, `app.py`, `static/index.html`, `run_audit.ipynb` o `requirements.txt`) importa ni depende de herramientas locales de desarrollo (Ollama, Qwen o servidores MCP), requiriendo en tiempo de ejecución únicamente **Python** y la variable de entorno **`GEMINI_API_KEY`**.

---

## Licencia

Distribuido bajo la licencia **MIT**. Consulta el archivo [LICENSE](./LICENSE) para más detalles (`Copyright (c) 2026 Erick Alexander Feliz López`).
