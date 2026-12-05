# -*- coding: utf-8 -*-
"""
Aplicación Web Interactiva (Diseño Responsive):
Modelo Predictivo y de Simulación de Escenarios del Índice de Desarrollo Humano (IDH)
en Centroamérica mediante Machine Learning.

Autores: Cristopher Alexander Flores Miranda & Angel Gabriel Zavala Padilla
Asignatura: Inteligencia Artificial - UNAH Campus Comayagua
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

# ---------------------------------------------------------------------------
# Configuración general de la página (sidebar en 'auto' para móviles)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Simulador IDH Centroamérica | ML",
    page_icon="🌎",
    layout="wide",
    initial_sidebar_state="auto",
)

sns.set_theme(style="whitegrid")


def inyectar_estilos_responsive():
    """Aplica reglas CSS adaptables para escritorio, tabletas y teléfonos móviles."""
    st.markdown(
        """
        <style>
        /* Contenedor principal fluido */
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1400px;
        }

        /* Tipografía fluida con clamp() */
        h1 {
            font-size: clamp(1.45rem, 2.6vw, 2.25rem) !important;
            line-height: 1.25 !important;
        }
        h2 {
            font-size: clamp(1.2rem, 2vw, 1.65rem) !important;
            line-height: 1.3 !important;
        }
        h3 {
            font-size: clamp(1.05rem, 1.6vw, 1.3rem) !important;
            line-height: 1.35 !important;
        }

        /* Tarjetas de métricas adaptables sin truncamiento de texto */
        [data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.07);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            height: 100%;
        }
        [data-testid="stMetricLabel"] p {
            font-size: clamp(0.78rem, 1vw, 0.92rem) !important;
            white-space: normal !important;
            word-break: break-word !important;
        }
        [data-testid="stMetricValue"] div {
            font-size: clamp(1.1rem, 2vw, 1.65rem) !important;
            white-space: normal !important;
            word-break: break-word !important;
            line-height: 1.2 !important;
        }
        [data-testid="stMetricDelta"] div {
            font-size: clamp(0.75rem, 0.95vw, 0.88rem) !important;
        }

        /* Pestañas con desplazamiento horizontal táctil en pantallas estrechas */
        [data-baseweb="tab-list"] {
            overflow-x: auto !important;
            overflow-y: hidden !important;
            flex-wrap: nowrap !important;
            -webkit-overflow-scrolling: touch;
            scrollbar-width: thin;
            gap: 0.25rem;
        }
        [data-baseweb="tab"] {
            white-space: nowrap !important;
            flex-shrink: 0 !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
        }

        /* Gráficos e imágenes siempre contenidos al 100% del ancho */
        [data-testid="stPyplotFigure"],
        [data-testid="stImage"] img,
        canvas {
            max-width: 100% !important;
            height: auto !important;
        }

        /* Breakpoint Tablet (641px - 992px): cuadrícula 2x2 para filas de 4 columnas */
        @media (max-width: 992px) and (min-width: 641px) {
            .block-container {
                padding-left: 1.25rem;
                padding-right: 1.25rem;
            }
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: 0.75rem !important;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 46% !important;
                min-width: 46% !important;
            }
        }

        /* Breakpoint Móvil (<= 640px): apilado vertical limpio y controles táctiles */
        @media (max-width: 640px) {
            .block-container {
                padding-top: 2.8rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            [data-testid="stHorizontalBlock"] {
                flex-direction: column !important;
                gap: 0.65rem !important;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                width: 100% !important;
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
            [data-testid="stMetric"] {
                padding: 0.7rem 0.85rem;
            }
            [data-baseweb="tab"] p {
                font-size: 0.85rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inyectar_estilos_responsive()

# Nombres estándar de archivos esperados en la raíz del repositorio
MODEL_PATH = Path("modelo_idh_centroamerica.pkl")
METADATA_PATHS = [
    Path("model_metadata.json"),
    Path("model.metadata.json"),
    Path("metadata_idh_centroamerica.json"),
]
DATA_PATH = Path("centroamerica.csv")

NUMERIC_FEATURES_DEFAULT = [
    "Gross National Income Per Capita (2021 PPP$)",
    "Expected Years of Schooling (years)",
    "Mean Years of Schooling (years)",
    "Population with at least some secondary education (% ages 25 and older)",
    "Life Expectancy at Birth (years)",
    "Maternal Mortality Ratio (deaths per 100,000 live births)",
    "Adolescent Birth Rate (births per 1,000 women ages 15-19)",
    "Population, total (millions)",
    "Carbon dioxide emissions per capita (production) (tonnes)",
    "Material footprint per capita (tonnes)",
]

INDICADORES_PERFIL_DEFAULT = [
    "Gross National Income Per Capita (2021 PPP$)",
    "Expected Years of Schooling (years)",
    "Mean Years of Schooling (years)",
    "Life Expectancy at Birth (years)",
    "Maternal Mortality Ratio (deaths per 100,000 live births)",
    "Adolescent Birth Rate (births per 1,000 women ages 15-19)",
    "Carbon dioxide emissions per capita (production) (tonnes)",
    "IDH",
]

# Etiquetas legibles en español para las 10 variables del modelo
ETIQUETAS_VARIABLES = {
    "Gross National Income Per Capita (2021 PPP$)": "INB per Cápita (2021 PPA $)",
    "Expected Years of Schooling (years)": "Años Esperados de Escolaridad (años)",
    "Mean Years of Schooling (years)": "Años Promedio de Escolaridad (años)",
    "Population with at least some secondary education (% ages 25 and older)": "Población con Educación Secundaria (% 25+ años)",
    "Life Expectancy at Birth (years)": "Esperanza de Vida al Nacer (años)",
    "Maternal Mortality Ratio (deaths per 100,000 live births)": "Razón de Mortalidad Materna (por 100,000 nacidos vivos)",
    "Adolescent Birth Rate (births per 1,000 women ages 15-19)": "Tasa de Natalidad Adolescente (por 1,000 mujeres 15-19)",
    "Population, total (millions)": "Población Total (millones)",
    "Carbon dioxide emissions per capita (production) (tonnes)": "Emisiones de CO2 per Cápita (toneladas)",
    "Material footprint per capita (tonnes)": "Huella Material per Cápita (toneladas)",
    "IDH": "Índice de Desarrollo Humano (IDH)",
}

# Variables donde un valor MENOR representa una mejora social/sanitaria
INDICADORES_INVERSOS = {
    "Maternal Mortality Ratio (deaths per 100,000 live births)",
    "Adolescent Birth Rate (births per 1,000 women ages 15-19)",
}


# ---------------------------------------------------------------------------
# Funciones de cálculo del IDH (Metodología oficial PNUD) y carga de datos
# ---------------------------------------------------------------------------
def calcular_componentes_idh(esperanza_vida: float, esc_esperada: float, esc_promedio: float, inb_pc: float) -> dict:
    """Calcula los índices dimensionales y el IDH según la media geométrica del PNUD."""
    idx_salud = np.clip((esperanza_vida - 20.0) / (85.0 - 20.0), 0.0, 1.0)
    idx_esc_esp = np.minimum(max(esc_esperada, 0.0), 18.0) / 18.0
    idx_esc_prom = np.minimum(max(esc_promedio, 0.0), 15.0) / 15.0
    idx_educacion = (idx_esc_esp + idx_esc_prom) / 2.0

    inb_seguro = max(inb_pc, 100.01)
    idx_ingresos = np.clip(
        (np.log(inb_seguro) - np.log(100.0)) / (np.log(75000.0) - np.log(100.0)),
        0.0,
        1.0,
    )

    idh = float((idx_salud * idx_educacion * idx_ingresos) ** (1.0 / 3.0))
    return {
        "IDH": round(idh, 4),
        "Índice de Salud": round(float(idx_salud), 4),
        "Índice de Educación": round(float(idx_educacion), 4),
        "Índice de Ingresos": round(float(idx_ingresos), 4),
    }


def categoria_pnud(idh: float) -> str:
    """Clasifica el IDH según los umbrales oficiales del PNUD."""
    if idh < 0.550:
        return "Desarrollo Humano Bajo (< 0.550)"
    if idh < 0.700:
        return "Desarrollo Humano Medio (0.550 - 0.699)"
    if idh < 0.800:
        return "Desarrollo Humano Alto (0.700 - 0.799)"
    return "Desarrollo Humano Muy Alto (>= 0.800)"


def limpiar_base_panel(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Estandariza nombres, ordena el panel, calcula el IDH PNUD y consolida educación secundaria."""
    df = df_raw.copy()
    for col in ["country_code", "country_name"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    df = df.sort_values(by=["country_name", "year"]).drop_duplicates().reset_index(drop=True)

    indice_salud = (df["Life Expectancy at Birth (years)"] - 20) / (85 - 20)
    indice_esc_esperada = np.minimum(df["Expected Years of Schooling (years)"], 18) / 18
    indice_esc_promedio = np.minimum(df["Mean Years of Schooling (years)"], 15) / 15
    indice_educacion = (indice_esc_esperada + indice_esc_promedio) / 2
    indice_ingresos = (
        np.log(df["Gross National Income Per Capita (2021 PPP$)"]) - np.log(100)
    ) / (np.log(75000) - np.log(100))
    df["IDH"] = ((indice_salud * indice_educacion * indice_ingresos) ** (1 / 3)).round(4)

    col_sec = "Population with at least some secondary education (% ages 25 and older)"
    if col_sec not in df.columns:
        df[col_sec] = (
            df["Population with at least some secondary education, female (% ages 25 and older)"]
            + df["Population with at least some secondary education, male (% ages 25 and older)"]
        ) / 2.0

    return df


def reconstruir_bundle_compatible(df_raw: pd.DataFrame) -> dict:
    """
    Reconstruye los artefactos de ML con los mismos hiperparámetros del notebook
    cuando existe incompatibilidad de versiones de scikit-learn en el archivo .pkl.
    """
    df = limpiar_base_panel(df_raw)
    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), NUMERIC_FEATURES_DEFAULT)]
    )
    X_prepared = preprocessor.fit_transform(df[NUMERIC_FEATURES_DEFAULT])

    kmeans_model = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans_model.fit(X_prepared)
    df["Cluster"] = kmeans_model.labels_

    perfil_clusters = df.groupby("Cluster")[INDICADORES_PERFIL_DEFAULT].mean().round(2)

    orden_clusters = perfil_clusters["IDH"].sort_values().index.tolist()
    nombres_niveles = ["Desarrollo Bajo", "Desarrollo Medio", "Desarrollo Alto"]
    mapeo_desarrollo = {int(c): nombre for c, nombre in zip(orden_clusters, nombres_niveles)}

    df["Nivel_Desarrollo"] = df["Cluster"].map(mapeo_desarrollo)
    y = df["Nivel_Desarrollo"]

    X_train, _, y_train, _ = train_test_split(
        X_prepared, y, test_size=0.25, random_state=42, stratify=y
    )

    dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt_model.fit(X_train, y_train)

    svm_model = SVC(kernel="rbf", C=1.0, probability=True, random_state=42)
    svm_model.fit(X_train, y_train)

    return {
        "preprocessor": preprocessor,
        "numeric_features": list(NUMERIC_FEATURES_DEFAULT),
        "kmeans_model": kmeans_model,
        "svm_model": svm_model,
        "dt_model": dt_model,
        "mapeo_desarrollo": mapeo_desarrollo,
        "perfil_clusters": perfil_clusters,
        "indicadores_perfil": list(INDICADORES_PERFIL_DEFAULT),
    }


@st.cache_resource
def cargar_artefactos():
    """Carga el paquete serializado .pkl y los metadatos JSON, con respaldo ante cambios de versión."""
    metadata = {}
    for meta_path in METADATA_PATHS:
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            break

    if not MODEL_PATH.exists():
        return None, metadata, "missing_pkl", None

    try:
        bundle = joblib.load(MODEL_PATH)
        return bundle, metadata, "pkl", None
    except Exception as exc:
        if DATA_PATH.exists():
            df_local = pd.read_csv(DATA_PATH)
            bundle = reconstruir_bundle_compatible(df_local)
            return bundle, metadata, "fallback", str(exc)
        return None, metadata, "error_pkl", str(exc)


@st.cache_data
def preparar_dataset(df_raw: pd.DataFrame, _bundle: dict) -> pd.DataFrame:
    """Aplica el preprocesamiento y asigna segmentos K-Means al dataset histórico."""
    df = limpiar_base_panel(df_raw)
    features = _bundle["numeric_features"]
    X_scaled = _bundle["preprocessor"].transform(df[features])
    df["Cluster"] = _bundle["kmeans_model"].predict(X_scaled)
    mapeo = _bundle["mapeo_desarrollo"]
    df["Nivel_Desarrollo"] = df["Cluster"].map(mapeo)
    return df


def generar_tabla_brechas(registro_actual: pd.Series, perfil_clusters: pd.DataFrame, mapeo_desarrollo: dict, nivel_objetivo: str) -> pd.DataFrame:
    """Calcula las brechas estructurales entre un registro actual y el centroide del nivel objetivo."""
    centroide_obj = perfil_clusters.loc[perfil_clusters.index.map(mapeo_desarrollo) == nivel_objetivo].iloc[0]

    filas = []
    for col in perfil_clusters.columns:
        if col not in registro_actual or pd.isna(registro_actual[col]):
            continue
        val_actual = round(float(registro_actual[col]), 2 if col != "IDH" else 4)
        val_meta = round(float(centroide_obj[col]), 2 if col != "IDH" else 4)
        diff = round(val_meta - val_actual, 2 if col != "IDH" else 4)

        if col in INDICADORES_INVERSOS:
            if diff < 0:
                accion = f"Reducir en {abs(diff)} unidades"
            else:
                accion = "Meta superada / Margen positivo"
        else:
            if diff > 0:
                accion = f"Incrementar en {diff} unidades"
            else:
                accion = "Meta alcanzada / Cumplida"

        filas.append(
            {
                "Indicador": ETIQUETAS_VARIABLES.get(col, col),
                "Variable Técnica": col,
                "Valor Actual": val_actual,
                "Meta de Transición": val_meta,
                "Brecha Estructural": diff,
                "Estado de Acción": accion,
            }
        )

    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Encabezado Principal
# ---------------------------------------------------------------------------
st.title("🌎 Modelo Predictivo y Simulador de Escenarios del IDH en Centroamérica")
st.markdown(
    "Herramienta interactiva basada en **Machine Learning (K-Means, SVM y Árboles de Decisión)** para estimar "
    "el comportamiento del Índice de Desarrollo Humano (IDH) y calcular brechas estructurales hacia metas de desarrollo."
)

# ---------------------------------------------------------------------------
# Carga y verificación de artefactos
# ---------------------------------------------------------------------------
bundle, metadata, estado_carga, detalle_error = cargar_artefactos()

if estado_carga == "missing_pkl":
    st.error(
        "⚠️ No se encontró el archivo **`modelo_idh_centroamerica.pkl`** en la carpeta raíz del proyecto."
    )
    st.info(
        "Asegúrate de colocar en la misma carpeta que `app.py` los siguientes archivos:\n"
        "- `modelo_idh_centroamerica.pkl` (modelo serializado desde Google Colab)\n"
        "- `model_metadata.json` (metadatos y métricas de validación)\n"
        "- `centroamerica.csv` (dataset histórico panel 1990–2023)"
    )
    st.stop()

if estado_carga == "error_pkl":
    st.error("⚠️ Error de compatibilidad al deserializar `modelo_idh_centroamerica.pkl` y no se encontró `centroamerica.csv`.")
    st.code(detalle_error)
    st.stop()

df_raw = None
if DATA_PATH.exists():
    df_raw = pd.read_csv(DATA_PATH)
else:
    st.sidebar.warning("No se detectó `centroamerica.csv` en la raíz.")
    archivo_subido = st.sidebar.file_uploader("Sube `centroamerica.csv` para iniciar:", type=["csv"])
    if archivo_subido is not None:
        df_raw = pd.read_csv(archivo_subido)

if df_raw is None:
    st.warning("Por favor agrega **`centroamerica.csv`** a la carpeta del proyecto (o súbelo en el panel izquierdo) para habilitar el simulador.")
    st.stop()

df_model = preparar_dataset(df_raw, bundle)
numeric_features = bundle["numeric_features"]
mapeo_desarrollo = bundle["mapeo_desarrollo"]
perfil_clusters = bundle["perfil_clusters"]

# ---------------------------------------------------------------------------
# Barra Lateral: Parámetros Base de Consulta
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Configuración de Escenario")

paises_disponibles = sorted(df_model["country_name"].unique().tolist())
idx_default_pais = paises_disponibles.index("Honduras") if "Honduras" in paises_disponibles else 0
pais_seleccionado = st.sidebar.selectbox("País de análisis:", paises_disponibles, index=idx_default_pais)

anios_pais = sorted(df_model[df_model["country_name"] == pais_seleccionado]["year"].unique().tolist(), reverse=True)
anio_seleccionado = st.sidebar.selectbox("Año base de referencia:", anios_pais, index=0)

registro_base = df_model[
    (df_model["country_name"] == pais_seleccionado) & (df_model["year"] == anio_seleccionado)
].iloc[0]

st.sidebar.markdown("---")
st.sidebar.subheader("📌 Estado Base Seleccionado")
st.sidebar.metric("IDH Base (PNUD)", f"{registro_base['IDH']:.4f}")
st.sidebar.write(f"**Segmento ML (K-Means):** `{registro_base['Nivel_Desarrollo']}`")
st.sidebar.caption(f"Clasificación PNUD: {categoria_pnud(registro_base['IDH'])}")

if estado_carga == "fallback":
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "ℹ️ Modo de compatibilidad activo: los modelos se sincronizaron automáticamente con la versión de "
        "scikit-learn del servidor."
    )

# ---------------------------------------------------------------------------
# Navegación por Pestañas (Según objetivos del Anteproyecto)
# ---------------------------------------------------------------------------
tab_sim, tab_metas, tab_eda, tab_info = st.tabs(
    [
        "🎛️ Simulador de Escenarios",
        "🎯 Calculadora de Brechas y Metas",
        "📈 Explorador Regional (1990–2023)",
        "🧪 Ficha Técnica y Métricas ML",
    ]
)

# ===========================================================================
# PESTAÑA 1: SIMULADOR DE ESCENARIOS DE POLÍTICA PÚBLICA / PLANES DE TRABAJO
# ===========================================================================
with tab_sim:
    st.subheader(f"Simulación de Impacto Multidimensional — {pais_seleccionado} ({anio_seleccionado})")
    st.caption(
        "Ajusta los indicadores socioeconómicos en las cuatro dimensiones del estudio para evaluar cómo cambia "
        "el IDH calculado y cómo reclasifican el escenario los modelos **SVM (RBF)** y **Árbol de Decisión**."
    )

    valores_simulados = {}

    col_d1, col_d2 = st.columns(2)

    with col_d1:
        st.markdown("#### 💰 Dimensión Económica")
        valores_simulados["Gross National Income Per Capita (2021 PPP$)"] = st.slider(
            ETIQUETAS_VARIABLES["Gross National Income Per Capita (2021 PPP$)"],
            min_value=1000.0,
            max_value=45000.0,
            value=float(np.clip(registro_base["Gross National Income Per Capita (2021 PPP$)"], 1000.0, 45000.0)),
            step=250.0,
        )

        st.markdown("#### 🎓 Dimensión Educativa")
        valores_simulados["Expected Years of Schooling (years)"] = st.slider(
            ETIQUETAS_VARIABLES["Expected Years of Schooling (years)"],
            min_value=4.0,
            max_value=18.0,
            value=float(np.clip(registro_base["Expected Years of Schooling (years)"], 4.0, 18.0)),
            step=0.1,
        )
        valores_simulados["Mean Years of Schooling (years)"] = st.slider(
            ETIQUETAS_VARIABLES["Mean Years of Schooling (years)"],
            min_value=1.0,
            max_value=15.0,
            value=float(np.clip(registro_base["Mean Years of Schooling (years)"], 1.0, 15.0)),
            step=0.1,
        )
        valores_simulados["Population with at least some secondary education (% ages 25 and older)"] = st.slider(
            ETIQUETAS_VARIABLES["Population with at least some secondary education (% ages 25 and older)"],
            min_value=5.0,
            max_value=100.0,
            value=float(np.clip(registro_base["Population with at least some secondary education (% ages 25 and older)"], 5.0, 100.0)),
            step=0.5,
        )

    with col_d2:
        st.markdown("#### 🏥 Dimensión de Salud y Demografía")
        valores_simulados["Life Expectancy at Birth (years)"] = st.slider(
            ETIQUETAS_VARIABLES["Life Expectancy at Birth (years)"],
            min_value=50.0,
            max_value=85.0,
            value=float(np.clip(registro_base["Life Expectancy at Birth (years)"], 50.0, 85.0)),
            step=0.2,
        )
        valores_simulados["Maternal Mortality Ratio (deaths per 100,000 live births)"] = st.slider(
            ETIQUETAS_VARIABLES["Maternal Mortality Ratio (deaths per 100,000 live births)"],
            min_value=5.0,
            max_value=300.0,
            value=float(np.clip(registro_base["Maternal Mortality Ratio (deaths per 100,000 live births)"], 5.0, 300.0)),
            step=1.0,
        )
        valores_simulados["Adolescent Birth Rate (births per 1,000 women ages 15-19)"] = st.slider(
            ETIQUETAS_VARIABLES["Adolescent Birth Rate (births per 1,000 women ages 15-19)"],
            min_value=10.0,
            max_value=160.0,
            value=float(np.clip(registro_base["Adolescent Birth Rate (births per 1,000 women ages 15-19)"], 10.0, 160.0)),
            step=0.5,
        )
        valores_simulados["Population, total (millions)"] = st.number_input(
            ETIQUETAS_VARIABLES["Population, total (millions)"],
            min_value=0.1,
            max_value=50.0,
            value=float(round(registro_base["Population, total (millions)"], 3)),
            step=0.1,
        )

        st.markdown("#### 🌱 Dimensión Ambiental")
        valores_simulados["Carbon dioxide emissions per capita (production) (tonnes)"] = st.slider(
            ETIQUETAS_VARIABLES["Carbon dioxide emissions per capita (production) (tonnes)"],
            min_value=0.1,
            max_value=6.0,
            value=float(np.clip(registro_base["Carbon dioxide emissions per capita (production) (tonnes)"], 0.1, 6.0)),
            step=0.05,
        )
        valores_simulados["Material footprint per capita (tonnes)"] = st.slider(
            ETIQUETAS_VARIABLES["Material footprint per capita (tonnes)"],
            min_value=1.0,
            max_value=25.0,
            value=float(np.clip(registro_base["Material footprint per capita (tonnes)"], 1.0, 25.0)),
            step=0.2,
        )

    # Preparar vector respetando el orden exacto de numeric_features
    df_sim = pd.DataFrame([valores_simulados])[numeric_features]
    X_sim_scaled = bundle["preprocessor"].transform(df_sim)

    # Inferencia con los tres modelos entrenados
    pred_svm = bundle["svm_model"].predict(X_sim_scaled)[0]
    probs_svm = bundle["svm_model"].predict_proba(X_sim_scaled)[0]
    clases_svm = bundle["svm_model"].classes_
    confianza_svm = float(np.max(probs_svm) * 100.0)

    pred_dt = bundle["dt_model"].predict(X_sim_scaled)[0]
    cluster_km = int(bundle["kmeans_model"].predict(X_sim_scaled)[0])
    pred_km = mapeo_desarrollo[cluster_km]

    # Cálculo dinámico del IDH simulado
    res_idh_sim = calcular_componentes_idh(
        esperanza_vida=valores_simulados["Life Expectancy at Birth (years)"],
        esc_esperada=valores_simulados["Expected Years of Schooling (years)"],
        esc_promedio=valores_simulados["Mean Years of Schooling (years)"],
        inb_pc=valores_simulados["Gross National Income Per Capita (2021 PPP$)"],
    )
    delta_idh = round(res_idh_sim["IDH"] - float(registro_base["IDH"]), 4)

    st.markdown("---")
    st.subheader("📊 Resultados de la Simulación")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        label="IDH Simulado (PNUD)",
        value=f"{res_idh_sim['IDH']:.4f}",
        delta=f"{delta_idh:+.4f} vs base",
    )
    m2.metric(
        label="Clasificación SVM (RBF)",
        value=pred_svm,
        delta=f"Confianza: {confianza_svm:.1f}%",
    )
    m3.metric(
        label="Clasificación Árbol Decisión",
        value=pred_dt,
    )
    m4.metric(
        label="Asignación Centroide K-Means",
        value=pred_km,
    )

    # Visualización de subíndices PNUD y probabilidades SVM (con ancho adaptable)
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        res_idh_base = calcular_componentes_idh(
            esperanza_vida=float(registro_base["Life Expectancy at Birth (years)"]),
            esc_esperada=float(registro_base["Expected Years of Schooling (years)"]),
            esc_promedio=float(registro_base["Mean Years of Schooling (years)"]),
            inb_pc=float(registro_base["Gross National Income Per Capita (2021 PPP$)"]),
        )
        df_sub = pd.DataFrame(
            {
                "Dimensión": ["Salud", "Educación", "Ingresos", "IDH Global"],
                "Base": [
                    res_idh_base["Índice de Salud"],
                    res_idh_base["Índice de Educación"],
                    res_idh_base["Índice de Ingresos"],
                    res_idh_base["IDH"],
                ],
                "Simulado": [
                    res_idh_sim["Índice de Salud"],
                    res_idh_sim["Índice de Educación"],
                    res_idh_sim["Índice de Ingresos"],
                    res_idh_sim["IDH"],
                ],
            }
        )
        fig_sub, ax_sub = plt.subplots(figsize=(6, 4))
        x_idx = np.arange(len(df_sub))
        width = 0.35
        ax_sub.bar(x_idx - width / 2, df_sub["Base"], width, label=f"Base ({anio_seleccionado})", color="#7f8c8d")
        ax_sub.bar(x_idx + width / 2, df_sub["Simulado"], width, label="Escenario Simulado", color="#2a9d8f")
        ax_sub.set_xticks(x_idx)
        ax_sub.set_xticklabels(df_sub["Dimensión"])
        ax_sub.set_ylim(0, 1.05)
        ax_sub.set_ylabel("Valor del Índice (0 - 1)")
        ax_sub.set_title("Comparativa de Subíndices del IDH (Base vs. Simulado)", fontweight="bold")
        ax_sub.legend()
        plt.tight_layout()
        st.pyplot(fig_sub, use_container_width=True)
        plt.close(fig_sub)

    with col_g2:
        df_probs = pd.DataFrame({"Nivel de Desarrollo": clases_svm, "Probabilidad (%)": probs_svm * 100})
        orden_niveles = ["Desarrollo Bajo", "Desarrollo Medio", "Desarrollo Alto"]
        df_probs["Nivel de Desarrollo"] = pd.Categorical(df_probs["Nivel de Desarrollo"], categories=orden_niveles, ordered=True)
        df_probs = df_probs.sort_values("Nivel de Desarrollo")

        fig_prob, ax_prob = plt.subplots(figsize=(6, 4))
        colores_bar = ["#e76f51", "#f4a261", "#2a9d8f"]
        bars = ax_prob.barh(df_probs["Nivel de Desarrollo"], df_probs["Probabilidad (%)"], color=colores_bar)
        ax_prob.set_xlim(0, 112)
        ax_prob.set_xlabel("Probabilidad Estimada (%)")
        ax_prob.set_title("Distribución de Probabilidad del Clasificador SVM", fontweight="bold")
        for bar in bars:
            w = bar.get_width()
            ax_prob.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig_prob, use_container_width=True)
        plt.close(fig_prob)

# ===========================================================================
# PESTAÑA 2: CALCULADORA DE BRECHAS Y METAS DE TRANSICIÓN
# ===========================================================================
with tab_metas:
    st.subheader(f"Calculadora de Brechas Estructurales — {pais_seleccionado} ({anio_seleccionado})")

    nivel_actual = registro_base["Nivel_Desarrollo"]
    if nivel_actual == "Desarrollo Bajo":
        objetivo_sugerido = "Desarrollo Medio"
    elif nivel_actual == "Desarrollo Medio":
        objetivo_sugerido = "Desarrollo Alto"
    else:
        objetivo_sugerido = "Desarrollo Alto"

    niveles_posibles = ["Desarrollo Bajo", "Desarrollo Medio", "Desarrollo Alto"]
    nivel_objetivo_sel = st.selectbox(
        "Nivel de desarrollo objetivo (centroide K-Means de referencia):",
        niveles_posibles,
        index=niveles_posibles.index(objetivo_sugerido),
    )

    st.info(
        f"**Diagnóstico actual:** {pais_seleccionado} en {anio_seleccionado} pertenece al segmento **{nivel_actual}** "
        f"(IDH = **{registro_base['IDH']:.4f}**). A continuación se detallan los incrementos o reducciones requeridas "
        f"para alcanzar el perfil promedio del segmento **{nivel_objetivo_sel}**."
    )

    df_brechas = generar_tabla_brechas(registro_base, perfil_clusters, mapeo_desarrollo, nivel_objetivo_sel)
    st.dataframe(
        df_brechas[["Indicador", "Valor Actual", "Meta de Transición", "Brecha Estructural", "Estado de Acción"]],
        use_container_width=True,
        hide_index=True,
    )

    csv_brechas = df_brechas.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📥 Descargar Plan de Metas e Indicadores (CSV)",
        data=csv_brechas,
        file_name=f"metas_idh_{pais_seleccionado.lower().replace(' ', '_')}_{anio_seleccionado}.csv",
        mime="text/csv",
    )

# ===========================================================================
# PESTAÑA 3: EXPLORADOR REGIONAL Y SERIES HISTÓRICAS (1990–2023)
# ===========================================================================
with tab_eda:
    st.subheader("Análisis Longitudinal y Perfiles de Desarrollo en Centroamérica")

    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        paises_graf = st.multiselect(
            "Selecciona los países a comparar:",
            paises_disponibles,
            default=paises_disponibles,
        )
    with col_f2:
        opciones_ind = list(perfil_clusters.columns)
        ind_graf = st.selectbox(
            "Indicador a visualizar:",
            opciones_ind,
            index=opciones_ind.index("IDH") if "IDH" in opciones_ind else 0,
            format_func=lambda c: ETIQUETAS_VARIABLES.get(c, c),
        )

    if paises_graf:
        df_filtrado = df_model[df_model["country_name"].isin(paises_graf)]
        fig_ts, ax_ts = plt.subplots(figsize=(10, 4.5))
        sns.lineplot(
            data=df_filtrado,
            x="year",
            y=ind_graf,
            hue="country_name",
            marker="o",
            markersize=4,
            ax=ax_ts,
        )
        ax_ts.set_title(f"Evolución Histórica: {ETIQUETAS_VARIABLES.get(ind_graf, ind_graf)}", fontweight="bold")
        ax_ts.set_xlabel("Año")
        ax_ts.set_ylabel(ETIQUETAS_VARIABLES.get(ind_graf, ind_graf))
        ax_ts.legend(title="País", bbox_to_anchor=(0.5, -0.18), loc="upper center", ncol=4, frameon=True)
        plt.tight_layout()
        st.pyplot(fig_ts, use_container_width=True)
        plt.close(fig_ts)

    st.markdown("#### Perfiles Promedio por Segmento Socioeconómico (Centroides K-Means)")
    perfil_legible = perfil_clusters.copy()
    perfil_legible.index = perfil_legible.index.map(mapeo_desarrollo)
    perfil_legible = perfil_legible.reindex(["Desarrollo Bajo", "Desarrollo Medio", "Desarrollo Alto"])
    perfil_legible.columns = [ETIQUETAS_VARIABLES.get(c, c) for c in perfil_legible.columns]
    st.dataframe(perfil_legible.round(2), use_container_width=True)

# ===========================================================================
# PESTAÑA 4: FICHA TÉCNICA Y VALIDACIÓN DEL MODELO
# ===========================================================================
with tab_info:
    st.subheader("Arquitectura Híbrida de Machine Learning y Validación")
    st.markdown(
        """
        El sistema combina **aprendizaje no supervisado** y **aprendizaje supervisado** sobre un panel longitudinal
        de 7 países centroamericanos (1990–2023):
        1. **Segmentación Estructural (K-Means, K=3):** Agrupa los registros históricos estandarizados en tres niveles
           de desarrollo (*Desarrollo Bajo*, *Desarrollo Medio* y *Desarrollo Alto*) para extraer centroides de referencia
           y calcular brechas estructurales.
        2. **Clasificación Supervisada (SVM con kernel RBF y Árbol de Decisión):** Entrenados sobre los perfiles segmentados
           para evaluar escenarios simulados por el usuario y categorizar automáticamente el nivel resultante.
        3. **Cálculo Normativo del IDH (PNUD):** Evalúa en paralelo la media geométrica oficial de salud, educación e ingresos.
        """
    )

    if metadata and "metricas_validacion" in metadata:
        mv = metadata["metricas_validacion"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Coeficiente de Silueta (K-Means)", f"{mv.get('kmeans_silueta', 'N/A')}")
        c2.metric("Índice Calinski-Harabasz", f"{mv.get('kmeans_calinski_harabasz', 'N/A')}")
        c3.metric("Índice Davies-Bouldin", f"{mv.get('kmeans_davies_bouldin', 'N/A')}")

        c4, c5, c6, c7 = st.columns(4)
        c4.metric("Accuracy Test — SVM (RBF)", f"{mv.get('svm_accuracy_test', 0)*100:.2f}%")
        c5.metric("CV 5-Folds — SVM (RBF)", f"{mv.get('svm_cv_mean', 0)*100:.2f}%")
        c6.metric("Accuracy Test — Árbol", f"{mv.get('dt_accuracy_test', 0)*100:.2f}%")
        c7.metric("CV 5-Folds — Árbol", f"{mv.get('dt_cv_mean', 0)*100:.2f}%")
    else:
        st.info("Coloca `model_metadata.json` en la raíz del repositorio para visualizar aquí las métricas registradas.")
