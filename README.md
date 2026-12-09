# SourceAudit — Auditoría Científica y Forense Determinista

**Video Demostrativo:** https://www.youtube.com/watch?v=DDh5Ugwon7c
**Caso de Prueba Multi-Tabla:** `external_test/` (informe sintético MIP-RD y 3 tablas CSV)


## 1. Descripción

**SourceAudit** audita de forma determinista (`temperature=0.0`, `seed=42`) artículos científicos e informes PDF contrastándolos frente a una o múltiples tablas CSV reales.
Reproduce cada cálculo desde cero en un **sandbox Python aislado** (sin red ni secretos), anclando páginas y líneas exactas (`[PAGE X]` / `L001:`) para impedir alucinaciones.
Sus guardrails *fail-closed* bloquean cifras sin respaldo tabular ejecutable y reconcilian los dictámenes individuales (`Verified`, `Contradicted`, `Cannot be assessed`) con el veredicto editorial global.

<img width="949" height="491" alt="Screenshot 2026-12-09 121913" src="https://github.com/user-attachments/assets/8e12f5d4-1a4c-4671-9622-22d5514251e1" />

---

## 2. Arquitectura y Flujo del Sistema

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

- **1. Ingesta y Catálogo Multi-Tabla (`src/ingestor.py`, `src/data_catalog.py`, `src/resource_fetcher.py`):** Ancla evidencia en `<untrusted_paper_evidence>` e inyecta esquemas, sumas, llaves `JOIN` compartidas y alertas de moneda sucia de todos los CSV.
- **2. Sandbox Python Aislado (`src/sandbox.py`):** Ejecuta verificaciones con sanitización `clean_num()` (`RD$`, `US$`, `$`, `€`, comas y `"N/A"`), cruces `pd.merge` y aislamiento `try/except` por `claim_id` (`CLAIM_ERROR`).
- **3. Auditoría con Cascada (`src/gemini_client.py`, `src/auditor.py`):** Prioriza afirmaciones cuantitativas, exige cobertura `CLAIM_CHECK` `1..N` sobre datos crudos y rota modelos ante límites de cuota (`429`/`503`).
- **4. Guardrails y Reconciliación (`src/validator.py`, `src/schemas.py`):** Valida citas contra `manifest["files"]`, degrada en modo *fail-closed* reclamos cuantitativos sin `CLAIM_CHECK` y reconcilia el veredicto global (`reconcile_editorial_recommendation`).
- **5. Orquestación y Web SSE (`run_audit.py`, `src/synthesizer.py`, `app.py`):** Ejecución paralela por CLI (`max_workers=2`) y visor forense en tiempo real vía SSE (`static/index.html`).

---

## 3. Instalación, Seguridad de API y Ejecución Local

```powershell
git clone https://github.com/FelizLopezDev/source-audit-agent-AiRobotix.git
cd source-audit-agent-AiRobotix
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configura `.env` en el servidor (ignorado por Git): `GEMINI_API_KEY=tu_api_key_de_gemini`

- **Seguridad de API:** `GEMINI_API_KEY` reside solo en el backend (`app.py` / `src/`); nunca se expone, almacena ni se solicita en el frontend.
- **Sandbox Depurado:** `src/sandbox.py` corre sin acceso a red y con variables de entorno limpias (sin `GEMINI_API_KEY` ni secretos del host).

```powershell
# Ejecutar las 39 pruebas automatizadas (mod1 a mod10)

**Video Demostrativo:** https://www.youtube.com/watch?v=DDh5Ugwon7c
**Caso de Prueba Multi-Tabla:** `external_test/` (informe sintético MIP-RD y 3 tablas CSV)

.\.venv\Scripts\python.exe -m pytest -v

# Levantar la app web en http://127.0.0.1:5000 (subir PDF + CSV directamente)

**Video Demostrativo:** https://www.youtube.com/watch?v=DDh5Ugwon7c
**Caso de Prueba Multi-Tabla:** `external_test/` (informe sintético MIP-RD y 3 tablas CSV)

.\.venv\Scripts\python.exe app.py
```

---

## 4. Métricas de Ejecución (Modelos, Tiempo y Costo por Documento)

- **Modelos:** **Gemini 2.5 Flash** como motor principal con rotación automática de respaldo ante límites de cuota (`429`).
- **Tiempo promedio:** **~12–18 s** en auditorías multi-CSV (12–32 págs.) y **~45–65 s** en expedientes de 100 páginas.
- **Costo estimado:** Entre **~US\$ 0.002 y US\$ 0.015 por documento**, según extensión en tokens.

| Benchmark | Artefactos | Veredicto Global | Hallazgos Verificados |
| :--- | :--- | :---: | :--- |
| **Control Positivo (`LoRA`, Hu et al. 2021)** | PDF + CSV | **`Accept (High)`** | Métricas reproducidas sin falsos positivos. |
| **Estrés Multisectorial (`stress04`)** | 100 págs. + 2 CSV | **`Major revision (High)`** | Detectadas las **3 discrepancias sembradas** (`pd.merge` y `BCR`). |
| **Auditoría Forense (`ext05`, ~13 s)** | PDF Fideicomiso RD + 3 CSV sucios | **`Reject (High)`** | Desfase `RD$ 160M`, factor de planta (`26.86%` vs `34.50%`) y certificación (`75.0%` vs `93.75%`). |

---

## 5. Caso de Fallo Documentado: Varianza de *Recall* en Ejecuciones Repetidas (A/A/A)

- **Síntoma observado:** Durante las pruebas de repetibilidad ejecutando el mismo documento varias veces consecutivas (ensayos **A/A/A**), el agente presentó alta varianza en el *recall* de extracción y resultados inconsistentes entre corridas: en algunas ejecuciones detectaba todas las discrepancias numéricas y en otras las omitía (falsos negativos) al seleccionar afirmaciones de forma estocástica y mezclar prosa descriptiva con métricas críticas.
- **Causa raíz:** Muestreo no determinista en la generación y ausencia de un criterio estricto de priorización sobre afirmaciones cuantitativas verificables frente a texto narrativo.
- **Mitigación implementada:**
  1. **Muestreo determinista:** Se fijaron `temperature=0.0` y `seed=42` en la configuración de llamadas al modelo para estabilizar la selección entre corridas repetidas.
  2. **Política de materialidad estadística (Step 1):** Se restringió la extracción para priorizar de forma exhaustiva estadísticos cuantitativos, proporciones y pruebas inferenciales susceptibles de verificación tabular, descartando prosa narrativa sin impacto empírico.
- **Resultado y límite residual:** La varianza entre ejecuciones consecutivas A/A/A se redujo drásticamente, estabilizando el *recall* en expedientes multi-tabla; como límite residual, si la API aplica *rate limiting* (`429`) y fuerza rotación hacia un modelo de respaldo ligero, las fórmulas ponderadas complejas pueden requerir descomposición explícita, escenario protegido mediante los guardrails *fail-closed* (`Cannot be assessed`).

---

*Licencia MIT — [LICENSE](./LICENSE) (`Copyright (c) 2026 Erick Alexander Feliz López`).*
