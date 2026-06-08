"""
Demo del Módulo 1 — Detección precoz de retinopatía por hidroxicloroquina
Clasificador OCTA tabular (MLP 32x32) con explicabilidad SHAP en vivo.

Ejecución:
    streamlit run app.py

Requiere el artefacto `modulo1_octa_demo.joblib` en el mismo directorio,
generado con `entrenar_y_serializar_modulo1.py`.
"""

import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st

ARTIFACT_PATH = "modulo1_octa_demo.joblib"

# Paleta sobria, coherente con un contexto clínico
COLOR_HCQ = "#c0392b"      # rojo apagado, clase HCQ
COLOR_CONTROL = "#2471a3"  # azul, clase control
COLOR_NEUTRAL = "#7f8c8d"

# Etiquetas legibles para el formulario y el gráfico SHAP.
# Las claves son los nombres exactos de las columnas del DataFrame original.
FEATURE_LABELS = {
    "N_DV_CHOROID_OCTA_60_60":                      "DV Coroides Nasal (60°)",
    "I_DV_CHOROID_OCTA_60_60_coroides_media":        "DV Cor. Media Inferior (60°)",
    "S_DV_CHOROID_OCTA_60_60_coroides_profunda":     "DV Cor. Profunda Superior (60°)",
    "N_OCTA_60_60_DV_PCM":                           "DV Plexo Medio Nasal (60°)",
    "Parafoveal_OCTA_60_60_DV_PCM":                  "DV Plexo Medio Parafoveal (60°)",
    "Perifoveal_DV_CHOROID_OCTA_45_45_coroides_media": "DV Cor. Media Perifoveal (45°)",
    "ZAF_DV_CHOROID_OCTA_45_45_coroides_profunda":   "DV Cor. Profunda Central (45°)",
    "I_DV_CHOROID_OCTA_45_45_coroides_profunda":     "DV Cor. Profunda Inferior (45°)",
    "N_DV_CHOROID_OCTA_45_45_coroides_profunda":     "DV Cor. Profunda Nasal (45°)",
    "T_DV_PCS_OCTA_45_45_2_6_15_6":                 "DV Plexo Superficial Temporal (45°)",
    "N_DV_PCS_OCTA_45_45_2_6_15_6":                 "DV Plexo Superficial Nasal (45°)",
    "Total_DV_PCS_OCTA_45_45_2_6_15_6":             "DV Plexo Superficial Total (45°)",
    "S_OCTA_45_45_DV_PCM":                           "DV Plexo Medio Superior (45°)",
    "N_OCTA_45_45_DV_PCM":                           "DV Plexo Medio Nasal (45°)",
    "S_OCTA_45_45_DV_PCP":                           "DV Plexo Profundo Superior (45°)",
    "N_OCTA_45_45_DV_TOTAL_ILM_BM":                 "DV Total Retina Nasal (45°)",
    "GMC":                                           "Grosor Macular Central",
}

st.set_page_config(
    page_title="Demo Módulo 1 · OCTA",
    page_icon="👁️",
    layout="wide",
)


# -----------------------------------------------------------------------------
# Carga de recursos (una sola vez)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Cargando modelo…")
def cargar_artefacto(path):
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_resource(show_spinner="Preparando explicador SHAP…")
def construir_explicador(_pipeline, _background):
    # Se explica la probabilidad de la clase HCQ del pipeline completo,
    # de modo que las contribuciones se expresan sobre la entrada real.
    def f(x):
        # SHAP a veces pasa arrays numpy en las llamadas; el pipeline
        # (y en particular IterativeImputer) fue ajustado con nombres
        # de características, así que convertimos arrays a DataFrame
        # usando las columnas del background cuando sea posible.
        if isinstance(x, np.ndarray):
            cols = getattr(_background, "columns", None)
            if cols is None:
                cols = features
            x = pd.DataFrame(x, columns=cols)
        return _pipeline.predict_proba(x)[:, 1]

    return shap.KernelExplainer(f, _background)


# -----------------------------------------------------------------------------
# Componentes visuales
# -----------------------------------------------------------------------------
def medidor_probabilidad(prob, umbral):
    """Medidor semicircular con la probabilidad y el umbral de decisión."""
    fig, ax = plt.subplots(figsize=(4.2, 2.4), subplot_kw={"aspect": "equal"})
    theta = np.linspace(np.pi, 0, 200)
    # Arco de fondo
    ax.plot(np.cos(theta), np.sin(theta), color="#dfe4e6", lw=14, solid_capstyle="round")
    # Arco coloreado hasta la probabilidad
    n = max(1, int(prob * len(theta)))
    color = COLOR_HCQ if prob >= umbral else COLOR_CONTROL
    ax.plot(np.cos(theta[:n]), np.sin(theta[:n]), color=color, lw=14, solid_capstyle="round")
    # Marca del umbral
    ang = np.pi * (1 - umbral)
    ax.plot([0.78 * np.cos(ang), 1.12 * np.cos(ang)],
            [0.78 * np.sin(ang), 1.12 * np.sin(ang)],
            color="#2c3e50", lw=2)
    ax.text(0, -0.18, f"{prob:.0%}", ha="center", va="center",
            fontsize=26, fontweight="bold", color=color)
    ax.text(0, -0.42, "prob. grupo HCQ", ha="center", va="center",
            fontsize=9, color=COLOR_NEUTRAL)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.55, 1.2)
    ax.axis("off")
    fig.tight_layout()
    return fig


def grafico_shap(features, valores, valor_base, prob, top_n=10):
    """Barras horizontales de las contribuciones SHAP más importantes."""
    orden = np.argsort(np.abs(valores))[::-1][:top_n]
    nombres = [features[i] for i in orden]
    contrib = [valores[i] for i in orden]
    colores = [COLOR_HCQ if c > 0 else COLOR_CONTROL for c in contrib]

    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(nombres) + 1.2))
    y = np.arange(len(nombres))[::-1]
    ax.barh(y, contrib, color=colores, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels([n if len(n) <= 42 else n[:39] + "…" for n in nombres], fontsize=8)
    ax.axvline(0, color="#2c3e50", lw=0.8)
    ax.set_xlabel("Contribución a la probabilidad de HCQ (valor SHAP)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# Interfaz
# -----------------------------------------------------------------------------
artefacto = cargar_artefacto(ARTIFACT_PATH)

st.title("Detección precoz de retinopatía por hidroxicloroquina")
st.caption("Módulo 1 · Clasificador OCTA tabular (MLP 32×32) con explicabilidad SHAP")

if artefacto is None:
    st.error(
        f"No se encuentra el artefacto **{ARTIFACT_PATH}**. "
        "Genéralo con `entrenar_y_serializar_modulo1.py` y colócalo en este directorio."
    )
    st.stop()

pipeline = artefacto["pipeline"]
features = artefacto["features"]
stats = artefacto["feature_stats"]
thr_youden = artefacto.get("threshold_youden", 0.581)
cv = artefacto.get("cv_metrics", {})

with st.expander("Sobre esta herramienta", expanded=True):
    st.markdown(
        "Esta aplicación es **demostrativa, no diagnóstica**. El modelo no predice "
        "toxicidad confirmada, sino la pertenencia al grupo de pacientes en tratamiento "
        "con hidroxicloroquina, utilizada como aproximación subclínica. El conjunto de "
        "datos es reducido y las métricas de referencia proceden de validación cruzada "
        "agrupada por paciente."
    )
    if cv:
        st.markdown(
            f"**Rendimiento de referencia** · AUC = {cv.get('auc', '—')}, "
            f"sensibilidad = {cv.get('sens', '—')}, especificidad = {cv.get('spec', '—')} "
            f"({cv.get('scheme', '')})."
        )

# --- Barra lateral: umbral y carga de ejemplo
st.sidebar.header("Configuración")
modo_umbral = st.sidebar.radio(
    "Umbral de decisión",
    ["Youden (equilibrado)", "Estándar (0,50)"],
    help="El umbral de Youden equilibra sensibilidad y especificidad; 0,50 es el clásico.",
)
umbral = thr_youden if modo_umbral.startswith("Youden") else 0.50
st.sidebar.metric("Umbral activo", f"{umbral:.3f}".replace(".", ","))

usar_mediana = st.sidebar.button("Cargar valores de ejemplo (medianas)")

# Si se pulsa el botón, volcar las medianas al session_state para que
# los controles `number_input` se actualicen automáticamente.
if usar_mediana:
    for _f in features:
        s_ = stats[_f]
        st.session_state[_f] = float(s_["median"])

# --- Formulario de entrada
st.subheader("Características OCTA")
st.caption("Introduce los valores de las características seleccionadas. "
           "Por defecto se cargan las medianas de la cohorte.")

valores = {}
cols = st.columns(3)
for i, f in enumerate(features):
    s = stats[f]
    with cols[i % 3]:
        default_val = float(s["median"])
        # Si existe en session_state (por ejemplo tras pulsar el botón),
        # usar ese valor; en caso contrario, usar la mediana por defecto.
        valores[f] = st.number_input(
            FEATURE_LABELS.get(f, f),
            value=st.session_state.get(f, default_val),
            help=f"{f}\nRango observado: {s['min']:.2f} – {s['max']:.2f}",
            format="%.3f",
            key=f,
        )

predecir = st.button("Predecir", type="primary", use_container_width=True)

# -----------------------------------------------------------------------------
# Predicción y explicación
# -----------------------------------------------------------------------------
if predecir:
    # Crear un DataFrame con los mismos nombres de columnas usados en entrenamiento
    x = pd.DataFrame([[valores[f] for f in features]], columns=features)

    # Validar que las columnas proporcionadas coinciden con las que espera el pipeline.
    expected = getattr(pipeline, "feature_names_in_", None)
    if expected is None:
        expected = list(features)
    else:
        expected = list(expected)
    provided = list(x.columns)

    if provided != expected:
        missing = [c for c in expected if c not in provided]
        extra = [c for c in provided if c not in expected]
        order_mismatch = (not missing and not extra) and (provided != expected)

        st.error("Desajuste en los nombres de las características de entrada.")
        st.write("Características esperadas:", ", ".join(expected))
        st.write("Características proporcionadas:", ", ".join(provided))
        detalles = []
        if missing:
            detalles.append("Faltan: " + ", ".join(missing))
        if extra:
            detalles.append("Extra: " + ", ".join(extra))
        if order_mismatch:
            detalles.append("El orden de las columnas no coincide con el esperado.")
        if detalles:
            st.write("Detalle: ", "; ".join(detalles))
        st.stop()

    prob = float(pipeline.predict_proba(x)[0, 1])
    es_hcq = prob >= umbral

    st.divider()
    col_a, col_b = st.columns([1, 1.3])

    with col_a:
        st.pyplot(medidor_probabilidad(prob, umbral))
        if es_hcq:
            st.markdown(
                f"<h4 style='color:{COLOR_HCQ}'>Clasificación: grupo HCQ</h4>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<h4 style='color:{COLOR_CONTROL}'>Clasificación: grupo control</h4>",
                unsafe_allow_html=True,
            )
        st.caption(
            f"Probabilidad {prob:.1%} frente al umbral "
            f"{umbral:.3f}".replace(".", ",")
        )

    with col_b:
        with st.spinner("Calculando contribuciones SHAP…"):
            explicador = construir_explicador(pipeline, artefacto["background"])
            sv = explicador.shap_values(x, nsamples=200, silent=True)
            sv = np.array(sv).reshape(-1)
            base = float(np.array(explicador.expected_value).reshape(-1)[0])
        st.markdown("**¿Qué empuja la predicción?**")
        labels_display = [FEATURE_LABELS.get(f, f) for f in features]
        st.pyplot(grafico_shap(labels_display, sv, base, prob))
        st.caption(
            "En rojo, las características que aumentan la probabilidad de pertenecer "
            "al grupo HCQ; en azul, las que la reducen hacia control."
        )
