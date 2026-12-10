# SourceAudit — Auditoría Científica y Forense Reproducible

**Video Demostrativo:** https://www.youtube.com/watch?v=DDh5Ugwon7c  
**Caso de Prueba Multi-Tabla:** `external_test/` (informe sintético MIP-RD y 3 tablas CSV)

## 1. Descripción

SourceAudit audita de forma reproducible (`temperature=0.0`, `seed=42`) artículos científicos e informes PDF contrastándolos frente a una o múltiples tablas CSV reales. Reproduce cada cálculo desde cero en un sandbox Python aislado (sin red ni secretos), anclando páginas y líneas exactas (`[PAGE X]` / `L001:`) para impedir alucinaciones. Sus guardrails deterministas en Python (*fail-closed*) bloquean cifras sin respaldo tabular ejecutable y reconcilian los dictámenes individuales (`Verified`, `Contradicted`, `Cannot be assessed`) con el veredicto editorial global.

## 2. Arquitectura y Flujo del Sistema

1. **Ingesta y Catálogo Multi-Tabla** (`src/ingestor.py`, `src/data_catalog.py`, `src/resource_fetcher.py`): Ancla evidencia en `<untrusted_paper_evidence>` e inyecta esquemas, sumas, llaves `JOIN` compartidas y alertas de moneda sucia de todos los CSV.
2. **Sandbox Python Aislado** (`src/sandbox.py`): Ejecuta verificaciones con sanitización `clean_num()` (`RD$`, `US$`, `$`, `€`, comas y `"N/A"`), cruces `pd.merge` y aislamiento `try/except` por `claim_id` (`CLAIM_ERROR`).
3. **Auditoría con Cascada** (`src/gemini_client.py`, `src/auditor.py`): Prioriza afirmaciones cuantitativas, exige cobertura `CLAIM_CHECK 1..N` sobre datos crudos y rota modelos ante límites de cuota (`429`/`503`).
4. **Guardrails y Reconciliación** (`src/validator.py`, `src/schemas.py`): Valida citas contra `manifest["files"]`, degrada en modo *fail-closed* reclamos cuantitativos sin `CLAIM_CHECK` y reconcilia el veredicto global (`reconcile_editorial_recommendation`).
5. **Orquestación y Web SSE** (`run_audit.py`, `src/synthesizer.py`, `app.py`): Ejecución paralela por CLI (`max_workers=2`) y visor forense en tiempo real vía SSE (`static/index.html`).

## 3. Instalación, Seguridad de API y Ejecución Local

```powershell
git clone [https://github.com/FelizLopezDev/source-audit-agent-AiRobotix.git](https://github.com/FelizLopezDev/source-audit-agent-AiRobotix.git)
cd source-audit-agent-AiRobotix
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configura `.env` en el servidor (ignorado por Git): `GEMINI_API_KEY=tu_api_key_de_gemini`

- **Seguridad de API:** `GEMINI_API_KEY` reside solo en el backend (`app.py` / `src/`); nunca se expone, almacena ni se solicita en el frontend.
- **Sandbox Depurado:** `src/sandbox.py` corre sin acceso a red y con variables de entorno limpias (sin `GEMINI_API_KEY` ni secretos del host).

```powershell
# Ejecutar las 43 pruebas automatizadas (mod1 a mod10)
.\.venv\Scripts\python.exe -m pytest -v

# Levantar la app web en [http://127.0.0.1:5000](http://127.0.0.1:5000) (subir PDF + CSV directamente)
.\.venv\Scripts\python.exe app.py
```

## 4. Métricas de Ejecución (Modelos, Tiempo y Costo por Documento)

- **Modelos:** Gemini 2.5 Flash como motor principal con rotación automática de respaldo ante límites de cuota (`429`).
- **Tiempo promedio:** ~10–18 s en auditorías multi-CSV (2–32 págs.) y ~45–65 s en expedientes de 100 páginas.
- **Costo estimado:** Entre `~US$ 0.002` y `~US$ 0.015` por documento según extensión en tokens (cálculo estimado generado por `TelemetryTracker` en `src/gemini_client.py` a partir del conteo de tokens de entrada/salida y las tarifas públicas por millón de tokens de Gemini Flash, no de facturación directa).

| Benchmark | Artefactos | Veredicto Global | Hallazgos Verificados |
| :--- | :--- | :---: | :--- |
| **Control Positivo (LoRA, Hu et al. 2021)** | PDF + CSV | **Accept (High)** | Métricas reproducidas sin falsos positivos. |
| **Estrés Multisectorial (stress04)** | 100 págs. + 2 CSV | **Major revision (High)** | Detectadas las 3 discrepancias sembradas (`pd.merge` y `BCR`). |
| **Auditoría Forense Energía (ext05, ~13 s)** | PDF Fideicomiso RD + 3 CSV sucios | **Major revision (High)** | Desfase en factor de planta (26.86 % vs 34.50 %) y certificación (75.0 % vs 93.75 %). |
| **Auditoría Forense Seguridad (ext06, ~11 s)** | PDF MIP-RD (2 págs.) + 3 CSV sucios | **Major revision (High)** | Desfase en resolución ponderada (61.41 % vs 78.50 %) y certificación (70.0 % vs 95.0 %). |

## 5. Caso de Fallo Documentado: Varianza de Recall en Ejecuciones Repetidas (A/A/A)

- **Síntoma observado:** Durante las pruebas de repetibilidad ejecutando el mismo documento varias veces consecutivas (ensayos A/A/A), el agente presentó alta varianza en el *recall* de extracción y resultados inconsistentes entre corridas: en algunas ejecuciones detectaba todas las discrepancias numéricas y en otras las omitía (falsos negativos) al seleccionar afirmaciones de forma estocástica y mezclar prosa descriptiva con métricas críticas.
- **Causa raíz:** Muestreo estocástico en la generación del LLM y ausencia de un criterio estricto de priorización sobre afirmaciones cuantitativas verificables frente a texto narrativo.
- **Mitigación implementada:**
  1. **Muestreo reproducible:** Se fijaron `temperature=0.0` y `seed=42` en la configuración de llamadas al modelo para estabilizar la selección entre corridas repetidas.
  2. **Política de materialidad estadística (Step 1):** Se restringió la extracción para priorizar de forma exhaustiva estadísticos cuantitativos, proporciones y pruebas inferenciales susceptibles de verificación tabular, descartando prosa narrativa sin impacto empírico.
- **Resultado y límite residual:** La varianza entre ejecuciones consecutivas A/A/A se redujo drásticamente, estabilizando el *recall* en expedientes multi-tabla; como límite residual, si la API aplica *rate limiting* (`429`) y fuerza rotación hacia un modelo de respaldo ligero, las fórmulas ponderadas complejas pueden requerir descomposición explícita, escenario protegido mediante los guardrails *fail-closed* (`Cannot be assessed`).
- **Alcance de reproducibilidad vs. determinismo:** Gemini no garantiza salidas bit a bit idénticas aun con `temperature=0.0` y `seed=42`; por eso el sistema aplica guardrails deterministas en Python (`CLAIM_CHECK`, verificación textual `exact_match` y reconciliación de veredictos) que no dependen de que el modelo sea determinista.

---

Licencia MIT — [LICENSE](LICENSE) (Copyright (c) 2026 Erick Alexander Feliz López).

