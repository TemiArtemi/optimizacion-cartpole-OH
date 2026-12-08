import functools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.baselines.reinforce import run_reinforce
from src.environments.cartpole_eval import (
    EXPERIMENT_ARCHITECTURE,
    CartpoleBatchEvaluator,
    evaluate_chromosome,
    play_episode,
)
from src.genetic.engine import EvolutionResult, GenerationStats, run_genetic_algorithm
from src.genetic.operators import gaussian_mutation, one_point_crossover
from src.genetic.random_search import run_random_search
from src.genetic.selection import tournament_selection
from src.networks.numpy_mlp import NumpyMLP, layer_shapes, random_chromosome
from src.utils.metrics import evaluations_to_target

METHOD_GENETIC = "Algoritmo genético (torneo k=3)"
METHOD_RANDOM = "Búsqueda aleatoria"
METHOD_REINFORCE = "REINFORCE (tasa 0.001)"
METHODS = (METHOD_GENETIC, METHOD_RANDOM, METHOD_REINFORCE)
POPULATION_SIZE = 50
EPISODES_PER_EVALUATION = 3
METHOD_SLUGS: dict[str, str] = {
    METHOD_GENETIC: "ga",
    METHOD_RANDOM: "random",
    METHOD_REINFORCE: "reinforce",
}
RESULT_CAPTIONS: dict[str, str] = {
    METHOD_GENETIC: (
        "La curva es el mejor fitness visto hasta cada punto: nunca baja porque el motor guarda "
        "aparte el mejor candidato encontrado (el elitismo, además, lo copia intacto a la siguiente "
        "generación), y se queda plana al alcanzar 500, la "
        "puntuación máxima de CartPole (500 pasos × 1 punto). Como cada evaluación son "
        f"{EPISODES_PER_EVALUATION} episodios, la métrica de arriba se lee directamente sobre la "
        "curva. En la memoria, con el mismo presupuesto de 9000 episodios, el AG alcanza 500 en "
        "1410 ± 952 episodios (5 de 5 semillas), el triple exacto de las 470 ± 317 evaluaciones."
    ),
    METHOD_RANDOM: (
        "La curva es el mejor fitness visto hasta cada punto y se queda plana al alcanzar 500. "
        "No hay selección ni cruce: cada candidato es una muestra independiente, así que la curva "
        "solo sube cuando por azar toca un buen controlador. En la memoria, con el mismo "
        "presupuesto de 9000 episodios, la búsqueda aleatoria alcanza 500 en 2940 ± 2198 episodios "
        "(5 de 5 semillas)."
    ),
    METHOD_REINFORCE: (
        "La curva es el mejor retorno de entrenamiento observado hasta cada episodio: REINFORCE no "
        "evalúa candidatos, cada episodio actualiza la política. La métrica de arriba reevalúa el "
        f"controlador final con {EPISODES_PER_EVALUATION} episodios —el mismo protocolo que los "
        "otros dos métodos—, por lo que puede diferir del máximo de la curva. Es un método "
        "secuencial por naturaleza: cada lote de 10 episodios se juega con la política que dejó el "
        "lote anterior, así que solo se podrían repartir los 10 episodios de un mismo lote, y aquí "
        "se ejecuta en serie. En la memoria, con el mismo presupuesto de 9000 episodios, alcanza 500 en "
        "4 de 5 semillas con 3818 ± 2155 episodios."
    ),
}
TARGET_FITNESS = 500.0
SEED_OFFSET = 10_000
WORKERS = 4
CONTROLLER_DIRECTORY = Path(__file__).resolve().parent / "controllers"


def init_chromosome(rng: np.random.Generator) -> np.ndarray:
    """Samples one random network chromosome for the experiment architecture."""
    return random_chromosome(EXPERIMENT_ARCHITECTURE, rng)


def train_genetic(budget: int, run_seed: int, on_generation: object) -> tuple[EvolutionResult, float]:
    """Runs the genetic algorithm on a parallel evaluator and returns it with the elapsed seconds."""
    mutation = functools.partial(gaussian_mutation, rate=0.1, sigma=0.1)
    with CartpoleBatchEvaluator(
        architecture=EXPERIMENT_ARCHITECTURE,
        episodes=EPISODES_PER_EVALUATION,
        workers=WORKERS,
        seed=run_seed + SEED_OFFSET,
    ) as evaluator:
        start = time.perf_counter()
        result = run_genetic_algorithm(
            init_fn=init_chromosome,
            selection_fn=tournament_selection,
            crossover_fn=one_point_crossover,
            mutation_fn=mutation,
            population_size=POPULATION_SIZE,
            max_evaluations=budget,
            population_fitness_fn=evaluator,
            seed=run_seed,
            on_generation=on_generation,
        )
        return result, time.perf_counter() - start


def train_random(budget: int, run_seed: int) -> tuple[EvolutionResult, float]:
    """Runs random search on a parallel evaluator and returns it with the elapsed seconds."""
    with CartpoleBatchEvaluator(
        architecture=EXPERIMENT_ARCHITECTURE,
        episodes=EPISODES_PER_EVALUATION,
        workers=WORKERS,
        seed=run_seed + SEED_OFFSET,
    ) as evaluator:
        start = time.perf_counter()
        result = run_random_search(
            population_fitness_fn=evaluator,
            init_fn=init_chromosome,
            population_size=POPULATION_SIZE,
            max_evaluations=budget,
            seed=run_seed,
        )
        return result, time.perf_counter() - start


def train_reinforce(budget: int, run_seed: int) -> tuple[object, float]:
    """Trains REINFORCE for the equivalent episode budget and returns it with the elapsed seconds."""
    start = time.perf_counter()
    result = run_reinforce(
        EXPERIMENT_ARCHITECTURE,
        episodes=budget * EPISODES_PER_EVALUATION,
        seed=run_seed,
    )
    return result, time.perf_counter() - start


def build_animation(states: np.ndarray, title: str) -> go.Figure:
    """Builds a plotly animation of the cart and pole from one recorded state trajectory."""
    frames: list[go.Frame] = []
    for step, state in enumerate(states):
        position = float(state[0])
        angle = float(state[2])
        pivot_x, pivot_y = position, 0.15
        top_x = pivot_x + 0.5 * np.sin(angle)
        top_y = pivot_y + 0.5 * np.cos(angle)
        frames.append(
            go.Frame(
                name=str(step),
                data=[
                    go.Scatter(
                        x=[pivot_x, pivot_x],
                        y=[pivot_y, pivot_y + 0.75],
                        mode="lines",
                        line=dict(color="gray", width=2, dash="dash"),
                    ),
                    go.Scatter(
                        x=[pivot_x],
                        y=[0.08],
                        mode="markers",
                        marker=dict(size=26, color="royalblue", symbol="square"),
                    ),
                    go.Scatter(
                        x=[pivot_x, top_x],
                        y=[pivot_y, top_y],
                        mode="lines",
                        line=dict(color="darkorange", width=6),
                    ),
                ],
            )
        )
    figure = go.Figure(data=frames[0].data, frames=frames)
    figure.update_layout(
        title=title,
        shapes=[
            dict(
                type="line",
                x0=-2.6,
                x1=2.6,
                y0=0.0,
                y1=0.0,
                line=dict(color="gray", width=3),
            )
        ],
        xaxis=dict(range=[-2.6, 2.6], title="posición del carrito (m)"),
        yaxis=dict(range=[-0.4, 1.5], title="altura (m)", scaleanchor="x"),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                bgcolor="#f0f2f6",
                bordercolor="#9aa0a6",
                font=dict(color="#262730"),
                x=0.0,
                y=1.12,
                xanchor="left",
                yanchor="top",
                buttons=[
                    dict(
                        label="▶ Reproducir",
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {"duration": 25, "redraw": True},
                                "fromcurrent": True,
                            },
                        ],
                    ),
                    dict(
                        label="⏸ Pausar",
                        method="animate",
                        args=[
                            [],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "fromcurrent": False,
                            },
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                currentvalue={"prefix": "Paso "},
                steps=[
                    dict(
                        label=str(step),
                        method="animate",
                        args=[
                            [str(step)],
                            {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"},
                        ],
                    )
                    for step in range(len(states))
                ],
            )
        ],
        height=560,
        showlegend=False,
    )
    return figure


def play_controller_episode(chromosome: np.ndarray, episode_seed: int) -> tuple[np.ndarray, int]:
    """Plays one episode with the given controller and returns its states and score."""
    network = NumpyMLP(EXPERIMENT_ARCHITECTURE, chromosome)
    trace = play_episode(network.forward, seed=episode_seed)
    return trace.states, len(trace.actions)


def save_controller(chromosome: np.ndarray, method: str, run_seed: int, fitness: float) -> Path:
    """Stores the best controller of a run so it can be replayed instantly later."""
    CONTROLLER_DIRECTORY.mkdir(parents=True, exist_ok=True)
    slug = METHOD_SLUGS.get(method, "custom")
    path = CONTROLLER_DIRECTORY / f"cartpole_{slug}_seed{run_seed}.npz"
    np.savez(
        path,
        chromosome=chromosome,
        architecture=np.array(EXPERIMENT_ARCHITECTURE),
        method=np.str_(method),
        fitness=np.float64(fitness),
    )
    return path


def list_controllers() -> list[str]:
    """Returns the file names of the saved controllers, sorted for stable selection."""
    if not CONTROLLER_DIRECTORY.exists():
        return []
    return sorted(path.name for path in CONTROLLER_DIRECTORY.glob("*.npz"))


def load_controller(file_name: str) -> tuple[np.ndarray, dict[str, object]]:
    """Reads one saved controller file back into memory, rejecting files of another architecture."""
    with np.load(CONTROLLER_DIRECTORY / file_name) as archive:
        chromosome = np.array(archive["chromosome"], dtype=np.float64)
        metadata = {
            "method": str(archive["method"]),
            "fitness": float(archive["fitness"]),
        }
    expected = int(sum(int(np.prod(shape)) for shape in layer_shapes(EXPERIMENT_ARCHITECTURE)))
    if len(chromosome) != expected:
        raise ValueError(
            f"Controller file {file_name} holds {len(chromosome)} weights but the experiment "
            f"architecture {EXPERIMENT_ARCHITECTURE} needs {expected}; it was saved with the "
            "old (4, 8, 2) network."
        )
    return chromosome, metadata


def render_training_results(
    result: object,
    method: str,
    seconds: float,
    run_seed: int,
) -> None:
    """Stores the training outcome in the session with a common episodes axis and its metrics."""
    if method == METHOD_REINFORCE:
        best_curve = np.asarray(result.best_curve, dtype=np.float64)
        episodes = np.arange(1, len(best_curve) + 1, dtype=np.int64)
        best_chromosome = np.asarray(result.final_chromosome, dtype=np.float64)
        best_fitness = evaluate_chromosome(
            best_chromosome,
            architecture=EXPERIMENT_ARCHITECTURE,
            episodes=EPISODES_PER_EVALUATION,
            seed=run_seed + SEED_OFFSET,
        )
    else:
        best_curve = np.asarray(result.best_curve, dtype=np.float64)
        episodes = np.asarray(result.evaluations_curve, dtype=np.int64) * EPISODES_PER_EVALUATION
        best_fitness = float(result.best_fitness)
        best_chromosome = np.asarray(result.best_chromosome, dtype=np.float64)
    st.session_state["cartpole_result"] = {
        "method": method,
        "best_curve": best_curve,
        "episodes": episodes,
        "best_fitness": best_fitness,
        "best_chromosome": best_chromosome,
        "seconds": seconds,
    }


def show_training_results() -> None:
    """Renders the stored training outcome: metrics, convergence curve and save button."""
    stored = st.session_state.get("cartpole_result")
    if stored is None:
        return
    method = stored["method"]
    best_fitness = stored["best_fitness"]
    episodes = stored["episodes"]
    best_curve = stored["best_curve"]
    target = evaluations_to_target(best_curve, episodes, TARGET_FITNESS)
    st.subheader(f"Resultado · {method}")
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Mejor fitness", f"{best_fitness:.1f}")
    metric_b.metric("Episodios hasta 500", "—" if target is None else f"{target:,}".replace(",", "."))
    metric_c.metric("Tiempo de búsqueda", f"{stored['seconds']:.1f} s")
    curve_frame = pd.DataFrame({"Mejor hasta la fecha": best_curve}, index=episodes)
    st.line_chart(
        curve_frame,
        height=260,
        x_label="Episodios jugados",
        y_label="Mejor fitness hasta la fecha",
    )
    st.caption(RESULT_CAPTIONS[method])
    if st.button("💾 Guardar mejor controlador"):
        path = save_controller(
            stored["best_chromosome"],
            stored["method"],
            int(st.session_state.get("cartpole_run_seed", 0)),
            best_fitness,
        )
        st.success(f"Controlador guardado en {path.name}")


def render_stored_animation() -> None:
    """Draws the episode stored in the session together with its playback controls."""
    animation = st.session_state.get("cartpole_animation")
    if animation is None:
        return
    figure = build_animation(
        np.asarray(animation["states"], dtype=np.float64),
        f"{animation['label']} · reproducción paso a paso",
    )
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    st.caption(
        f"Pasos sobrevividos: {int(animation['score'])} · el botón ▶ reproduce, ⏸ pausa y la barra "
        "inferior permite avanzar o retroceder paso a paso."
    )


def render_animation_section() -> None:
    """Shows the animation controls for the current or any saved controller."""
    st.divider()
    st.subheader("🎬 Ver el controlador en acción")
    st.caption(
        "El episodio termina en cuanto el palo se inclina más de 12° o el carrito sale de la vía "
        "(reglas del juego), por lo que nunca verás una caída completa: la línea discontinua gris "
        "es la vertical de referencia para apreciar la inclinación del palo."
    )
    stored = st.session_state.get("cartpole_result")
    animation_column, saved_column = st.columns([3, 2], gap="large")
    with animation_column:
        episode_seed = st.number_input("Semilla del episodio", 0, 99999, 42, key="cartpole_episode_seed")
        if stored is not None and st.button("Reproducir el controlador entrenado"):
            states, score = play_controller_episode(stored["best_chromosome"], int(episode_seed))
            st.session_state["cartpole_animation"] = {
                "states": states,
                "score": score,
                "label": "Controlador entrenado",
            }
        elif stored is None:
            st.caption("Entrena un controlador o carga uno guardado para verlo en movimiento.")
    with saved_column:
        controllers = list_controllers()
        if not controllers:
            st.caption("Aún no hay controladores guardados.")
        else:
            selected = st.selectbox("Controladores guardados", controllers)
            if st.button("Reproducir controlador guardado"):
                try:
                    chromosome, metadata = load_controller(selected)
                except ValueError as error:
                    st.error(f"No se pudo cargar {selected}: {error}")
                else:
                    states, score = play_controller_episode(chromosome, int(episode_seed))
                    st.session_state["cartpole_animation"] = {
                        "states": states,
                        "score": score,
                        "label": str(metadata["method"]),
                    }
    render_stored_animation()


def render_method_explainer() -> None:
    """Shows plain-language explanations of every piece used by the search methods."""
    st.divider()
    st.subheader("📚 Cómo funciona cada pieza")
    explanations = (
        (
            "🎯 ¿Qué mide el fitness?",
            "El **fitness** de un controlador es la recompensa media que obtiene en "
            f"{EPISODES_PER_EVALUATION} episodios jugados con condiciones iniciales distintas "
            "(posición y velocidad del carrito, ángulo y velocidad angular del palo se muestrean al azar). Cada episodio vale "
            "como máximo 500 puntos: un punto por cada paso que el palo se mantiene en pie, de modo "
            "que 500 es el objetivo. Valorar varios episodios en lugar de uno reduce el ruido: con "
            "un solo episodio, la misma red puede parecer excelente o pésima según la suerte del inicio.",
        ),
        (
            "🧬 Selección por torneo (k = 3)",
            "Para elegir un padre se extraen al azar 3 candidatos de la población y se queda el "
            "mejor de los tres; se repite hasta tener dos padres y se genera la siguiente población. "
            "El valor k = 3 es un equilibrio: con k = 1 sería azar puro (no habría selección) y con "
            "k igual al tamaño de la población siempre ganaría el mismo, una presión tan alta que los "
            "genes ganadores se copiarían demasiado rápido y la exploración moriría.",
        ),
        (
            "✂️ Cruce de un punto",
            "El **cruce de un punto** elige al azar una posición del cromosoma (la lista plana de "
            "pesos) y crea dos hijos: cada uno toma los pesos del primer padre antes de ese punto y "
            "los del segundo después. Así se combinan bloques de pesos que ya funcionaban por "
            "separado, que es la idea central de la recombinación.",
        ),
        (
            "🔬 Mutación gaussiana",
            "Tras el cruce, cada peso tiene un 10 % de probabilidad de recibir un ruido gaussiano de "
            "desviación típica 0,1. Es la única fuente de información nueva: sin mutación, todos los "
            "individuos descenderían de los mismos antepasados y la población convergería a una única "
            "solución de la que no podría escapar. Al ser una perturbación pequeña y continua, encaja "
            "con que los pesos sean números reales.",
        ),
        (
            "📈 REINFORCE sin población",
            "**REINFORCE** no evalúa candidatos: entrena una sola red (la política) y la ajusta con "
            "el gradiente de la recompensa. Tras cada lote de 10 episodios aumenta la probabilidad de las "
            "acciones que estuvieron presentes en los momentos buenos y la reduce en los malos, "
            "restando como línea base la recompensa media del lote para que las actualizaciones no se "
            "disparen. Como cada lote se juega con la política que dejó el anterior, el "
            "entrenamiento es secuencial: por eso se muestra sin evaluación paralela.",
        ),
        (
            "🎲 Búsqueda aleatoria como línea base",
            "La **búsqueda aleatoria** muestrea controladores al azar y se queda con el mejor, sin "
            "selección ni cruce. No compite: es la línea base honesta. Cualquier mejora del algoritmo "
            "genético debe medirse frente a lo que lograría el mismo presupuesto de episodios sin "
            "usar ninguna información, y así se descarta que el resultado se deba solo a la suerte de "
            "muestrear muchos candidatos.",
        ),
    )
    for title, text in explanations:
        with st.expander(title):
            st.markdown(text)


def render_cartpole_tab() -> None:
    """Renders the whole CartPole tab: controls, training, results and animation."""
    st.markdown(
        f"Entrena un controlador de la red $(4,16,16,2)$ sin gradientes y míralo mantener "
        "el polo en equilibrio. Todos los métodos comparten el mismo presupuesto: cada "
        f"evaluación del AG y de la búsqueda aleatoria son {EPISODES_PER_EVALUATION} episodios, "
        f"y REINFORCE entrena exactamente ese mismo número de episodios."
    )
    controls_column, results_column = st.columns([1, 2], gap="large")
    with controls_column:
        method = st.selectbox("Método de búsqueda", METHODS, key="cartpole_method")
        budget = st.slider("Presupuesto (evaluaciones)", 500, 3000, 1000, 250, key="cartpole_budget")
        run_seed = st.number_input("Semilla de ejecución", 0, 9999, 0, key="cartpole_search_seed")
        if method == METHOD_REINFORCE:
            episode_budget = f"{budget * EPISODES_PER_EVALUATION:,}".replace(",", ".")
            st.caption(
                f"REINFORCE entrena {episode_budget} episodios con esta misma semilla, de forma "
                "secuencial: cada lote de 10 episodios usa la política que dejó el lote anterior."
            )
        else:
            st.caption(f"Se evaluarán {budget:,} candidatos con {EPISODES_PER_EVALUATION} episodios cada uno.".replace(",", "."))
        train_clicked = st.button("Entrenar", type="primary", width="stretch")
    with results_column:
        if train_clicked:
            st.session_state["cartpole_run_seed"] = int(run_seed)
            if method == METHOD_GENETIC:
                progress_bar = st.progress(0.0, text="Evolucionando…")
                live_chart = st.empty()
                generation_values: list[float] = []
                generation_episodes: list[int] = []

                def live_callback(stats: GenerationStats) -> None:
                    generation_values.append(stats.best_so_far)
                    generation_episodes.append(stats.evaluations * EPISODES_PER_EVALUATION)
                    progress_bar.progress(
                        min(stats.evaluations / budget, 1.0),
                        text=f"Generación {stats.generation + 1}",
                    )
                    live_chart.line_chart(
                        pd.DataFrame(
                            {"Mejor hasta la fecha": generation_values},
                            index=generation_episodes,
                        ),
                        height=260,
                        x_label="Episodios jugados",
                        y_label="Mejor fitness hasta la fecha",
                    )

                with st.spinner("Evolucionando…"):
                    result, seconds = train_genetic(int(budget), int(run_seed), live_callback)
                progress_bar.empty()
                live_chart.empty()
            elif method == METHOD_RANDOM:
                with st.spinner("Muestreando candidatos aleatorios…"):
                    result, seconds = train_random(int(budget), int(run_seed))
            else:
                with st.spinner("Entrenando la política con REINFORCE…"):
                    result, seconds = train_reinforce(int(budget), int(run_seed))
            render_training_results(result, method, float(seconds), int(run_seed))
        show_training_results()
    render_animation_section()
    render_method_explainer()
