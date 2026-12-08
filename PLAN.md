# PLAN DE TRABAJO

Fichero vivo y breve: refleja **qué está hecho** y **qué toca a continuación**. Se actualiza al cerrar cada subtarea. Los detalles técnicos no van aquí, sino en el chat y en la memoria.

**Última actualización:** 2026-12-08

---

## 1. Estado del proyecto

**Propuesta A4 — Neuroevolución:** algoritmos genéticos (AG) para optimizar redes neuronales en dos vertientes:

1. Pesos de una red pequeña en *CartPole-v1* (NumPy puro), comparados con retropropagación.
2. Arquitectura e hiperparámetros de una red mayor entrenada con gradiente (PyTorch) sobre datos tabulares del UCI Repository.

### Hecho

- [x] Repositorio inicial: `enunciado.md`, `AGENTS.md`, `requirements.txt`, `.gitignore`.
- [x] Fase 0 (2026-10-27): `red_base.py` migrado a `src/` (red, operadores y evaluación en módulos separados, en inglés, sin comentarios, con type hints), fitness multi-episodio con semilla y `render_mode` corregido. Verificado con `python -m tests.smoke_test`.
- [x] Fase 1 (2026-10-30): motor genético desde cero (selección, elitismo, presupuesto de evaluaciones), línea base de búsqueda aleatoria, 9 tests y verificación en CartPole.
- [x] Fase 2 (2026-10-30): evaluación paralela con *speedup* medido, utilidades de métricas y figuras, comparación de operadores y baseline REINFORCE con comparación de tres métodos bajo igual presupuesto de episodios.
- [x] Fase 3 (2026-11-02): dataset UCI *Letter Recognition* documentado, red PyTorch, cromosoma mixto de hiperparámetros, evaluación paralela y experimento de comparación (AG, búsqueda aleatoria y configuración por defecto) verificado con `python -m experiments.phase3_check`.
- [x] Ampliación (2026-11-15): interfaz web Streamlit de demostración (`app/`: CartPole con entrenamiento en vivo y animación; Letter con configurador y búsqueda), con pruebas propias (`python3 -m tests.app_smoke_test`).
- [x] Revisión completa (2026-12-06): código, tests, cifras y enunciado; añadidos pseudocódigo, complejidad y contrastes de Wilcoxon (`experiments.paired_tests`) a la memoria.
- [x] Corrección de la app (2026-12-07): los 9 puntos de la revisión externa, en cuatro fases. A: arquitectura oficial `(4,16,16,2)` centralizada en `src/`, eje y métricas en episodios, leyendas por método con cifras de la memoria, búsqueda aleatoria en paralelo, guardado por método y rechazo de ficheros antiguos. B: pestaña Letter con épocas únicas (20), arranque en `DEFAULT_CONFIG`, exactitud en test vía `evaluate_config_with_test` y resultado manual obsoleto detectado. C: explicaciones en `st.expander`, referencia en hilo secundario, animación con pausa/barra y docstrings en inglés. D: 4 tests nuevos; las 7 suites quedan en verde.
- [x] Primera pasada de revisión de la memoria (2026-12-07): autores en portada, 12 referencias todas citadas, compilación limpia con `tectonic` y cifras de la app idénticas a las de la memoria; corregidos README, `07_implementacion` y `13_uso_ia` (la interfaz solo ha *añadido* a `src/`, no lo modifica sin más) y la pestaña Letter quedó descrita al día.
- [x] Auditoría de la corrección de la app (2026-12-08): test retirado del configurador manual, referencia y prueba manual con la misma semilla, textos de elitismo y REINFORCE corregidos, ejes de Letter en evaluaciones y estimación de duración de la búsqueda.

### Decisiones de diseño (provisionales, confirmar con el equipo)

- Baseline de retropropagación (Fase 2): **REINFORCE en NumPy puro** (policy gradient), no PyTorch.
- PyTorch se usa solo en la Fase 3 (entrenar con gradiente sobre UCI).
- Sin ampliaciones (NEAT, CMA-ES, visualización, más entornos) hasta tener la base hecha.

### Tarea inmediata

- **Fase 4:** lectura conjunta del equipo de la memoria (especialmente `13_uso_ia.tex`) y de la interfaz corregida en el navegador (`app/`), y preparación de la presentación opcional en clase.

---

## 2. Plan por fases

### Fase 0 — Estructura e higiene del código ✅

- [x] Migrado a `src/networks/numpy_mlp.py`, `src/genetic/operators.py`, `src/environments/cartpole_eval.py`.
- [x] Código en inglés, cero comentarios `#`, docstrings de una línea, type hints.
- [x] Fitness multi-episodio con semilla; `render_mode` corregido en Gymnasium.
- [x] `requirements.txt` con versiones fijadas, `.gitignore` ampliado, README esqueleto.
- [x] Verificación: `python -m tests.smoke_test` en verde.

### Fase 1 — Motor genético desde cero ✅

- [x] `src/genetic/selection.py` (torneo y ruleta), `src/genetic/engine.py` (elitismo, presupuesto de evaluaciones, historia de convergencia) y `src/genetic/random_search.py`.
- [x] 9 tests (`python3 -m tests.phase1_test`) y verificación en CartPole (`experiments/phase1_check.py`, figura en `results/figures/`).
- Decisión: la verificación usa una red 4-16-16-2 y fitness robusto (condiciones iniciales nuevas en cada evaluación, sembradas por ejecución); con la red pequeña (4, 8, 2) la búsqueda aleatoria satura el entorno y la comparación no es informativa.

### Fase 2 — Experimentación rigurosa en CartPole ✅

- [x] Evaluación paralela (`concurrent.futures`) con semillas preasignadas y *speedup* medido en `experiments/parallel_speedup.py` (figura y log en `results/`).
- [x] Experimentos con múltiples semillas: media, desviación típica, curvas de convergencia (utilidades en `src/utils/` y validación en `experiments/phase1_check.py`).
- [x] Comparación de operadores: torneo vs ruleta; cruce un punto vs uniforme vs BLX-α; mutación gaussiana (`experiments/operator_comparison.py`, 5 semillas por configuración).
- [x] Baseline REINFORCE en NumPy frente al AG (misma red, mismo presupuesto de 9000 episodios) en `experiments/reinforce_comparison.py`.
- [x] Scripts en `experiments/`, figuras en `results/figures/`, logs en `results/logs/` (convención establecida y aplicada).

### Fase 3 — Vertiente UCI con gradiente ✅

- [x] Elegir dataset tabular del UCI y documentar origen y licencia (`data/README.md`).
- [x] `src/networks/torch_mlp.py` entrenado con PyTorch.
- [x] AG sobre arquitectura e hiperparámetros (cromosoma mixto discreto/continuo) como caja negra.
- [x] Comparar con búsqueda aleatoria y con una configuración por defecto (`experiments/phase3_check.py`, 5 semillas).

### Fase 4 — Memoria y entregables

- [ ] Memoria según la estructura del enunciado (incluye apartado de uso de IA): borrador completo en `memoria/` (compila con `tectonic memoria/main.tex` desde la raíz); primera pasada de revisión hecha (2026-12-07), pendiente la lectura conjunta del equipo.
- [x] README definitivo con instalación, ejecución y regeneración de experimentos.
- [x] Regeneración de tablas y figuras a partir de scripts reproducibles (AG y búsqueda aleatoria reproducen cifras idénticas entre máquinas; REINFORCE y PyTorch varían entre CPUs por BLAS, documentado). Corregido el conteo de episodios y el fitness compartido de la aleatoria (2026-12-06).
- [ ] Presentación opcional (decidir cuando haya resultados).

### Ampliaciones posibles (sin comprometer)

- NEAT, CMA-ES, animación/visualización del agente, LunarLander. Decidir cuando la base esté lista.

---

## 3. Reglas de actualización

1. Al cerrar cada subtarea: pasarla a **Hecho**, actualizar la **Tarea inmediata** y la fecha; los cambios de plan se acuerdan en el chat antes de escribirlos aquí.
2. Mantener el fichero por debajo de ~100 líneas: si crece, resumir la fase cerrada a una o dos líneas o trasladar los detalles a la memoria.
3. Este fichero registra **estado y próximos pasos**, no explicaciones técnicas ni resultados (eso va en el chat o en la memoria).
