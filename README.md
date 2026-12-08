# Optimización de redes neuronales con algoritmos genéticos (neuroevolución)

Proyecto de la asignatura **Optimización y Heurística** (Grado en Ciencia e Ingeniería de Datos, ULPGC) — propuesta A4.

El proyecto desarrolla desde cero algoritmos genéticos para optimizar redes neuronales en dos vertientes:

1. **Pesos en CartPole:** optimización directa de los pesos de una red pequeña en el entorno *CartPole-v1* de Gymnasium (función objetivo no diferenciable), comparada con búsqueda aleatoria y con el método de gradiente REINFORCE.
2. **Arquitectura e hiperparámetros en UCI:** optimización de la arquitectura y los hiperparámetros de una red mayor entrenada con descenso por gradiente (PyTorch) sobre el conjunto tabular *Letter Recognition* del UCI Machine Learning Repository, comparada con búsqueda aleatoria y con una configuración por defecto.

## Requisitos

- Python 3.11–3.13 (las versiones exactas de `requirements.txt` están fijadas para estos intérpretes; en el desarrollo se comprobó también con Python 3.14 usando `numpy==2.5.4` y `matplotlib==3.11.2` en lugar de los *pines* de `requirements.txt`).
- Dependencias listadas en `requirements.txt` (NumPy, Gymnasium, pygame, matplotlib, PyTorch).
- CPU multicor: la evaluación paralela de poblaciones usa `concurrent.futures.ProcessPoolExecutor`.

## Instalación

Linux / macOS / WSL:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Preparación de los datos

Los datos de UCI no se versionan (tamaño y licencia): se descargan y preprocesan con un único comando, que genera `data/letter/{train,val,test}.npz` a partir del archivo oficial con la partición oficial y la estandarización ajustada solo sobre entrenamiento (ver `data/README.md` para origen, DOI y licencia):

```bash
python -m data.prepare_letter
```

## Estructura del repositorio

```
├── data/                    descarga y preprocesado del dataset UCI Letter Recognition
├── results/
│   ├── figures/             figuras de convergencia y speedup (en español)
│   └── logs/                registros en bruto de cada experimento
├── src/
│   ├── networks/            redes neuronales: numpy_mlp.py (CartPole), torch_mlp.py (UCI)
│   ├── genetic/             motor evolutivo, selección, operadores y cromosoma mixto
│   ├── baselines/           REINFORCE en NumPy puro (línea base de gradiente)
│   ├── environments/        evaluación en CartPole (serial y paralela)
│   ├── evaluation/          fitness de configuraciones UCI (entrenamiento en paralelo)
│   ├── uci/                 carga y preprocesado del dataset
│   └── utils/               métricas, gráficas y utilidades de semillas
├── tests/                   siete baterías de comprobación (seis del núcleo y una de la interfaz)
├── experiments/             scripts de experimentos reproducibles
├── app/                     interfaz de demostración con Streamlit
├── PLAN.md                  estado del proyecto y plan vivo
├── AGENTS.md                guía de operación y reglas de desarrollo
└── enunciado.md             enunciado de la asignatura
```

## Ejecución

### Comprobaciones (desde la raíz del repositorio)

```bash
python -m tests.smoke_test        # red NumPy, operadores y evaluación CartPole
python -m tests.phase1_test       # selección, motor, baseline aleatoria, cruces
python -m tests.parallel_test     # evaluación paralela y semillas preasignadas
python -m tests.utils_test        # métricas compartidas
python -m tests.reinforce_test    # REINFORCE (incluye verificación por diferencias finitas)
python -m tests.phase3_test       # dataset, torch_mlp, cromosoma mixto y evaluador UCI
```

Los tests de Fase 3 que dependen del dataset omiten con un mensaje explícito si `data/letter/` no existe; genere los datos antes de ejecutarlos.

### Experimentos

| Comando | Contenido | Duración aproximada (8 workers) |
| --- | --- | --- |
| `python -m experiments.parallel_speedup` | speedup de la evaluación paralela | ~3 min |
| `python -m experiments.phase1_check` | AG vs búsqueda aleatoria en CartPole (5 semillas) | ~7 min |
| `python -m experiments.operator_comparison` | torneo vs ruleta y cruces (4 configuraciones × 5 semillas) | ~10 min |
| `python -m experiments.reinforce_comparison` | AG vs aleatoria vs REINFORCE a igual presupuesto de episodios | ~8 min |
| `python -m experiments.phase3_check` | AG vs aleatoria vs configuración por defecto en Letter Recognition (5 semillas) | ~1 h 45 min |
| `python -m experiments.paired_tests` | contrastes de Wilcoxon por pares a partir de los logs anteriores | ~1 s |

Cada experimento guarda su figura en `results/figures/` y sus datos en bruto en `results/logs/` (`paired_tests` solo lee los logs de `phase1_check`, `operator_comparison` y `phase3_check` y escribe `paired_tests.log`). La reproducibilidad por semillas es estricta **en la misma máquina**: el algoritmo genético y la búsqueda aleatoria en NumPy (Fases 1 y 2) reproducen cifras idénticas entre las máquinas probadas, mientras que REINFORCE y el entrenamiento con PyTorch de la Fase 3 pueden variar entre CPUs distintas (los productos matriciales usan rutinas BLAS dependientes del hardware): REINFORCE pasó de 3/5 a 4/5 semillas resueltas al regenerarlo en otro entorno, y PyTorch varía en el cuarto decimal, sin alterar las conclusiones. Las duraciones registradas en los logs son tiempos de pared dependientes de la máquina (`parallel_speedup` es, por naturaleza, un experimento de tiempos).

## Interfaz de demostración (Streamlit)

Para la presentación opcional existe una interfaz web local que **conduce el código de `src/` sin alterar su lógica** (los únicos cambios que ha motivado en `src/` son dos añadidos aditivos —la constante de arquitectura oficial y el protocolo de evaluación en test—, reutilizados también por los experimentos; no forma parte de los entregables científicos ni afecta a los resultados):

```bash
python3 -m streamlit run app/main.py
```

Se ejecuta desde la raíz del repositorio y se abre en el navegador (en WSL, `http://localhost:8501`):

- **Pestaña CartPole-v1:** entrenamiento del AG con curva de convergencia en vivo (también búsqueda aleatoria y REINFORCE), animación del controlador aprendido o de uno guardado, y guardado de controladores en `app/controllers/` para reproducirlos al instante.
- **Pestaña Letter Recognition:** configurador manual de los 10 hiperparámetros (el mismo `decode` del proyecto) con entrenamiento en segundos y exactitud en validación frente a la referencia por defecto (con la misma semilla por defecto), y búsqueda automática (AG o aleatoria) con curva de exactitud, mejor configuración decodificada, exactitud en test e historial de pruebas. El test solo se muestra para la mejor configuración de la búsqueda, reentrenada una sola vez con train+validación como en la memoria: en el configurador manual se omite para que no sirva de criterio de elección. La referencia por defecto se entrena en un hilo en segundo plano para que el arranque no se bloquee.

La interfaz tiene sus propias pruebas (`python3 -m tests.app_smoke_test`), incluida la renderización completa de la aplicación con `streamlit.testing` sin necesidad de navegador.

## Plan de trabajo

El estado actual del proyecto y las tareas pendientes se mantienen en [`PLAN.md`](PLAN.md).

## Uso de IA

Apartado obligatorio en la memoria final: descripción de las herramientas de IA utilizadas, tareas realizadas, ejemplos de peticiones relevantes y valoración crítica.
