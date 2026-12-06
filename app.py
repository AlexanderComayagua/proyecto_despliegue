# -*- coding: utf-8 -*-
"""
Aplicación Web Interactiva (Diseño Producto + Responsive + Pronóstico Multinivel > 2023):
Observatorio y Simulador del Índice de Desarrollo Humano (IDH) en Centroamérica.

Cristopher Alexander Flores Miranda
Angel Gabriel Zavala Padilla
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib as mpl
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
# Configuración general de la página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Calculadora de Metas Socioeconómicas | Centroamérica",
    page_icon="🌎",
    layout="wide",
    initial_sidebar_state="auto",
)

# Paleta institucional unificada (PNUD / Analítica Estratégica)
PALETA_EJECUTIVA = {
    "primario": "#0F3D5E",
    "secundario": "#1E6F9F",
    "acento": "#0D9488",
    "alerta": "#D97706",
    "peligro": "#DC2626",
    "neutro": "#64748B",
}

PALETA_PAISES = [
    "#0F3D5E",
    "#0D9488",
    "#D97706",
    "#2563EB",
    "#DC2626",
    "#7C3AED",
    "#059669",
]


def configurar_estilo_graficos():
    """Configura un estilo editorial limpio y consistente para las gráficas."""
    sns.set_theme(style="whitegrid")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Inter", "Segoe UI", "Arial"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlecolor": "#0F172A",
            "axes.labelcolor": "#334155",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


configurar_estilo_graficos()


def inyectar_estilos_producto():
    """Inyecta estilos de plataforma analítica moderna (modo claro/oscuro) y responsive."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        /* Contenedor principal fluido */
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.8rem;
            padding-left: 2.2rem;
            padding-right: 2.2rem;
            max-width: 1440px;
        }

        /* Encabezado limpio estilo plataforma analítica */
        .app-header {
            background: linear-gradient(135deg, #0B2545 0%, #134074 58%, #0D9488 100%);
            border-radius: 16px;
            padding: 1.55rem 2rem;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 24px -6px rgba(11, 37, 69, 0.28);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }
        .app-kicker {
            display: inline-block;
            background: rgba(13, 148, 136, 0.28);
            border: 1px solid rgba(94, 234, 212, 0.35);
            color: #CCFBF1;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .app-title {
            font-size: clamp(1.35rem, 2.4vw, 2rem);
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 0.4rem 0;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }
        .app-subtitle {
            font-size: clamp(0.88rem, 1.1vw, 1rem);
            line-height: 1.5;
            color: rgba(241, 245, 249, 0.9);
            margin: 0;
            max-width: 860px;
        }
        .app-authors {
            margin-top: 0.9rem;
            padding-top: 0.65rem;
            border-top: 1px solid rgba(255, 255, 255, 0.22);
            font-size: clamp(0.78rem, 0.95vw, 0.88rem);
            font-weight: 600;
            color: #CCFBF1;
            letter-spacing: 0.02em;
        }

        /* Encabezados de sección */
        .section-header {
            border-left: 4px solid #0D9488;
            padding-left: 0.85rem;
            margin: 0.25rem 0 1rem 0;
        }
        .section-header h3 {
            margin: 0;
            font-size: clamp(1.08rem, 1.45vw, 1.3rem);
            font-weight: 700;
        }
        .section-header p {
            margin: 0.2rem 0 0 0;
            font-size: 0.88rem;
            opacity: 0.8;
        }

        /* Tarjetas de dimensión equilibradas (st.container(border=True)) */
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 14px !important;
            border: 1px solid rgba(148, 163, 184, 0.24) !important;
            background: rgba(148, 163, 184, 0.04) !important;
            padding: 0.25rem 0.35rem !important;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }

        .dim-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.45rem 0.75rem;
            border-radius: 9px;
            margin-bottom: 0.65rem;
            background: linear-gradient(90deg, rgba(19, 64, 116, 0.16) 0%, rgba(13, 148, 136, 0.08) 100%);
            border-left: 4px solid #0D9488;
        }
        .dim-header-title {
            font-size: 0.95rem;
            font-weight: 700;
            letter-spacing: -0.01em;
        }
        .dim-header-tag {
            font-size: 0.72rem;
            font-weight: 600;
            opacity: 0.75;
            padding: 0.15rem 0.5rem;
            border-radius: 6px;
            background: rgba(148, 163, 184, 0.15);
        }

        /* Tarjetas KPI */
        [data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(248, 250, 252, 0.05) 0%, rgba(148, 163, 184, 0.08) 100%);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-top: 3px solid #0D9488;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            height: 100%;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.08);
        }
        [data-testid="stMetricLabel"] p {
            font-size: clamp(0.75rem, 0.92vw, 0.86rem) !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            opacity: 0.82;
            white-space: normal !important;
            word-break: break-word !important;
        }
        [data-testid="stMetricValue"] div {
            font-size: clamp(1.12rem, 1.85vw, 1.58rem) !important;
            font-weight: 800 !important;
            white-space: normal !important;
            word-break: break-word !important;
            line-height: 1.2 !important;
        }
        [data-testid="stMetricDelta"] div {
            font-size: clamp(0.74rem, 0.88vw, 0.85rem) !important;
            font-weight: 600 !important;
        }

        /* Pestañas tipo cápsula */
        [data-baseweb="tab-list"] {
            background-color: rgba(148, 163, 184, 0.10);
            padding: 0.35rem;
            border-radius: 12px;
            gap: 0.35rem;
            overflow-x: auto !important;
            overflow-y: hidden !important;
            flex-wrap: nowrap !important;
            -webkit-overflow-scrolling: touch;
            scrollbar-width: thin;
            border-bottom: none !important;
        }
        [data-baseweb="tab"] {
            border-radius: 9px !important;
            padding: 0.5rem 1rem !important;
            font-weight: 600 !important;
            white-space: nowrap !important;
            flex-shrink: 0 !important;
            border-bottom: none !important;
        }
        [aria-selected="true"][data-baseweb="tab"] {
            background-color: #134074 !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 6px rgba(19, 64, 116, 0.28);
        }
        [aria-selected="true"][data-baseweb="tab"] p {
            color: #FFFFFF !important;
        }

        /* Sidebar */
        .sidebar-brand {
            background: linear-gradient(135deg, #0B2545 0%, #134074 100%);
            color: #FFFFFF;
            padding: 0.85rem 1rem;
            border-radius: 12px;
            margin-bottom: 0.85rem;
        }
        .sidebar-brand-title {
            font-size: 0.92rem;
            font-weight: 700;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.76rem;
            opacity: 0.85;
            margin: 0.18rem 0 0 0;
        }

        /* Botones de descarga */
        .stDownloadButton button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            border: 1px solid #0D9488 !important;
        }
        .stDownloadButton button:hover {
            background-color: #0D9488 !important;
            color: #FFFFFF !important;
        }

        /* Gráficos contenidos */
        [data-testid="stPyplotFigure"],
        [data-testid="stImage"] img,
        canvas {
            max-width: 100% !important;
            height: auto !important;
            border-radius: 10px;
        }

        /* Breakpoint Tablet (641px - 992px) */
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

        /* Breakpoint Móvil (<= 640px) */
        @media (max-width: 640px) {
            .block-container {
                padding-top: 2.5rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            .app-header {
                padding: 1.15rem 1.1rem;
                border-radius: 12px;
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
                padding: 0.75rem 0.9rem;
            }
            [data-baseweb="tab"] {
                padding: 0.45rem 0.75rem !important;
            }
            [data-baseweb="tab"] p {
                font-size: 0.82rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inyectar_estilos_producto()

# Archivos del repositorio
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

LIMITES_VARIABLES = {
    "Gross National Income Per Capita (2021 PPP$)": (1000.0, 45000.0),
    "Expected Years of Schooling (years)": (4.0, 18.0),
    "Mean Years of Schooling (years)": (1.0, 15.0),
    "Population with at least some secondary education (% ages 25 and older)": (5.0, 100.0),
    "Life Expectancy at Birth (years)": (50.0, 85.0),
    "Maternal Mortality Ratio (deaths per 100,000 live births)": (5.0, 300.0),
    "Adolescent Birth Rate (births per 1,000 women ages 15-19)": (10.0, 160.0),
    "Population, total (millions)": (0.1, 50.0),
    "Carbon dioxide emissions per capita (production) (tonnes)": (0.1, 6.0),
    "Material footprint per capita (tonnes)": (1.0, 25.0),
}

ETIQUETAS_VARIABLES = {
    "Gross National Income Per Capita (2021 PPP$)": "INB per Cápita (2021 PPA $)",
    "Expected Years of Schooling (years)": "Años Esperados de Escolaridad (años)",
    "Mean Years of Schooling (years)": "Años Promedio de Escolaridad (años)",
    "Population with at least some secondary education (% ages 25 and older)": "Población con Educación Secundaria (% 25+ años)",
    "Life Expectancy at Birth (years)": "Esperanza de Vida al Nacer (años)",
    "Maternal Mortality Ratio (deaths per 100,000 live births)": "Razón de Mortalidad Materna (por 100,000 nacidos vivos)",
    "Adolescent Birth Rate (births per 1,000 women ages 15-19)": "Tasa de Natalidad Adolescente (por 1,000 mujeres 15-19)",
    "Population, total (millions)": "Población Promedio por País (millones)",
    "Carbon dioxide emissions per capita (production) (tonnes)": "Emisiones de CO2 per Cápita (toneladas)",
    "Material footprint per capita (tonnes)": "Huella Material per Cápita (toneladas)",
    "IDH": "Índice de Desarrollo Humano (IDH)",
}

INDICADORES_INVERSOS = {
    "Maternal Mortality Ratio (deaths per 100,000 live births)",
    "Adolescent Birth Rate (births per 1,000 women ages 15-19)",
}

GRUPOS_PREDEFINIDOS = {
    "Triángulo Norte (GT, HN, SV)": ["Guatemala", "Honduras", "El Salvador"],
    "CA-4 (GT, HN, SV, NI)": ["Guatemala", "Honduras", "El Salvador", "Nicaragua"],
    "Bloque Sur (CR, PA)": ["Costa Rica", "Panama"],
    "Selección personalizada": None,
}


# ---------------------------------------------------------------------------
# Funciones de cálculo del IDH (Metodología oficial PNUD), proyección y carga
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
    """Reconstruye los artefactos de ML con los mismos hiperparámetros ante cambios de versión."""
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


def evaluar_vector_ml(fila_vals: dict, _bundle: dict) -> dict:
    """Evalúa un diccionario de 10 indicadores con SVM, Árbol de Decisión, K-Means e IDH PNUD."""
    features = _bundle["numeric_features"]
    comp_idh = calcular_componentes_idh(
        esperanza_vida=fila_vals["Life Expectancy at Birth (years)"],
        esc_esperada=fila_vals["Expected Years of Schooling (years)"],
        esc_promedio=fila_vals["Mean Years of Schooling (years)"],
        inb_pc=fila_vals["Gross National Income Per Capita (2021 PPP$)"],
    )
    df_vec = pd.DataFrame([fila_vals])[features]
    X_vec_scaled = _bundle["preprocessor"].transform(df_vec)

    pred_svm = _bundle["svm_model"].predict(X_vec_scaled)[0]
    probs_svm = _bundle["svm_model"].predict_proba(X_vec_scaled)[0]
    conf_svm = float(np.max(probs_svm) * 100.0)
    pred_dt = _bundle["dt_model"].predict(X_vec_scaled)[0]
    pred_km = _bundle["mapeo_desarrollo"][int(_bundle["kmeans_model"].predict(X_vec_scaled)[0])]

    return {
        "IDH": comp_idh["IDH"],
        "Índice de Salud": comp_idh["Índice de Salud"],
        "Índice de Educación": comp_idh["Índice de Educación"],
        "Índice de Ingresos": comp_idh["Índice de Ingresos"],
        "SVM": pred_svm,
        "Confianza_SVM": round(conf_svm, 1),
        "Arbol_Decision": pred_dt,
        "KMeans": pred_km,
        "probs_svm": probs_svm,
    }


def proyectar_pais_individual(
    df_model: pd.DataFrame,
    _bundle: dict,
    pais: str,
    anio_base: int,
    anio_objetivo: int,
) -> pd.DataFrame:
    """Proyecta la trayectoria anual de un país individual desde anio_base hasta anio_objetivo."""
    df_pais = df_model[(df_model["country_name"] == pais) & (df_model["year"] <= anio_base)].sort_values("year")
    registro_base = df_pais[df_pais["year"] == anio_base].iloc[0]
    df_ventana = df_pais.tail(15)

    features = _bundle["numeric_features"]
    pendientes = {}
    x_hist = df_ventana["year"].to_numpy(dtype=float)

    for col in features:
        y_hist = df_ventana[col].to_numpy(dtype=float)
        if len(x_hist) >= 2 and np.std(x_hist) > 0:
            slope = float(np.polyfit(x_hist, y_hist, 1)[0])
        else:
            slope = 0.0
        pendientes[col] = slope

    horizonte = max(int(anio_objetivo - anio_base), 1)
    factor_amortiguacion = 0.96

    filas = []
    for paso in range(0, horizonte + 1):
        anio_curr = int(anio_base + paso)
        if paso == 0:
            fila_vals = {col: float(registro_base[col]) for col in features}
        else:
            f_paso = sum(factor_amortiguacion ** k for k in range(paso))
            fila_vals = {}
            for col in features:
                val_b = float(registro_base[col])
                v_min, v_max = LIMITES_VARIABLES.get(col, (-1e9, 1e9))
                fila_vals[col] = float(np.clip(val_b + pendientes[col] * f_paso, v_min, v_max))

        eval_ml = evaluar_vector_ml(fila_vals, _bundle)
        filas.append(
            {
                "country_name": pais,
                "year": anio_curr,
                "IDH": eval_ml["IDH"],
                "Índice de Salud": eval_ml["Índice de Salud"],
                "Índice de Educación": eval_ml["Índice de Educación"],
                "Índice de Ingresos": eval_ml["Índice de Ingresos"],
                "SVM": eval_ml["SVM"],
                "Confianza_SVM": eval_ml["Confianza_SVM"],
                "Arbol_Decision": eval_ml["Arbol_Decision"],
                "KMeans": eval_ml["KMeans"],
                **fila_vals,
            }
        )

    return pd.DataFrame(filas)


def agregar_grupo_por_anio(df_panel: pd.DataFrame, _bundle: dict) -> pd.DataFrame:
    """Consolida un conjunto de países por año mediante promedio ponderado por población."""
    features = _bundle["numeric_features"]
    pop_col = "Population, total (millions)"
    filas = []

    for anio, grupo in df_panel.groupby("year"):
        pesos = grupo[pop_col].to_numpy(dtype=float)
        if np.sum(pesos) <= 0:
            pesos = np.ones(len(grupo), dtype=float)

        fila_vals = {}
        for col in features:
            if col == pop_col:
                fila_vals[col] = float(np.mean(pesos))
            else:
                vals = grupo[col].to_numpy(dtype=float)
                fila_vals[col] = float(np.average(vals, weights=pesos))

        eval_ml = evaluar_vector_ml(fila_vals, _bundle)
        filas.append(
            {
                "year": int(anio),
                "Poblacion_Acumulada_M": round(float(np.sum(pesos)), 2),
                "IDH": eval_ml["IDH"],
                "Índice de Salud": eval_ml["Índice de Salud"],
                "Índice de Educación": eval_ml["Índice de Educación"],
                "Índice de Ingresos": eval_ml["Índice de Ingresos"],
                "SVM": eval_ml["SVM"],
                "Confianza_SVM": eval_ml["Confianza_SVM"],
                "Arbol_Decision": eval_ml["Arbol_Decision"],
                "KMeans": eval_ml["KMeans"],
                **fila_vals,
            }
        )

    return pd.DataFrame(filas).sort_values("year").reset_index(drop=True)


def construir_escenario_multinivel(
    df_model: pd.DataFrame,
    _bundle: dict,
    paises_objetivo: list,
    anio_base: int,
    anio_objetivo: int,
    valores_finales_usuario: dict = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Genera serie histórica consolidada, trayectoria proyectada y desglose por país."""
    features = _bundle["numeric_features"]

    df_hist_sub = df_model[
        (df_model["country_name"].isin(paises_objetivo)) & (df_model["year"] <= anio_base)
    ].copy()
    df_hist_consolidado = agregar_grupo_por_anio(df_hist_sub, _bundle)

    lista_proj_paises = [
        proyectar_pais_individual(df_model, _bundle, p, anio_base, anio_objetivo)
        for p in paises_objetivo
    ]
    df_detalle_paises = pd.concat(lista_proj_paises, ignore_index=True)
    df_tend_consolidada = agregar_grupo_por_anio(df_detalle_paises, _bundle)

    if valores_finales_usuario is None:
        return df_hist_consolidado, df_tend_consolidada, df_detalle_paises

    horizonte = max(int(anio_objetivo - anio_base), 1)
    tendencia_obj = df_tend_consolidada.iloc[-1]
    filas_ajustadas = []

    for idx_row, row in df_tend_consolidada.iterrows():
        progreso = idx_row / horizonte
        fila_vals = {}
        for col in features:
            v_min, v_max = LIMITES_VARIABLES.get(col, (-1e9, 1e9))
            ajuste = float(valores_finales_usuario[col]) - float(tendencia_obj[col])
            fila_vals[col] = float(np.clip(float(row[col]) + ajuste * progreso, v_min, v_max))

        eval_ml = evaluar_vector_ml(fila_vals, _bundle)
        filas_ajustadas.append(
            {
                "year": int(row["year"]),
                "Poblacion_Acumulada_M": round(fila_vals["Population, total (millions)"] * len(paises_objetivo), 2),
                "IDH": eval_ml["IDH"],
                "Índice de Salud": eval_ml["Índice de Salud"],
                "Índice de Educación": eval_ml["Índice de Educación"],
                "Índice de Ingresos": eval_ml["Índice de Ingresos"],
                "SVM": eval_ml["SVM"],
                "Confianza_SVM": eval_ml["Confianza_SVM"],
                "Arbol_Decision": eval_ml["Arbol_Decision"],
                "KMeans": eval_ml["KMeans"],
                **fila_vals,
            }
        )

    df_trayectoria_final = pd.DataFrame(filas_ajustadas)
    return df_hist_consolidado, df_trayectoria_final, df_detalle_paises


def generar_tabla_brechas(
    registro_actual: pd.Series,
    perfil_clusters: pd.DataFrame,
    mapeo_desarrollo: dict,
    nivel_objetivo: str,
    horizonte_anios: int = 1,
) -> pd.DataFrame:
    """Calcula las brechas estructurales y el ritmo anual necesario hacia el nivel objetivo."""
    centroide_obj = perfil_clusters.loc[perfil_clusters.index.map(mapeo_desarrollo) == nivel_objetivo].iloc[0]

    filas = []
    for col in perfil_clusters.columns:
        if col not in registro_actual or pd.isna(registro_actual[col]):
            continue
        decimales = 4 if col == "IDH" else 2
        val_actual = round(float(registro_actual[col]), decimales)
        val_meta = round(float(centroide_obj[col]), decimales)
        diff = round(val_meta - val_actual, decimales)
        ritmo_anual = round(diff / max(horizonte_anios, 1), decimales + 1)

        if col in INDICADORES_INVERSOS:
            if diff < 0:
                accion = f"Reducir {abs(diff)} ({abs(ritmo_anual)}/año)"
            else:
                accion = "Meta superada / Margen positivo"
        else:
            if diff > 0:
                accion = f"Aumentar +{diff} (+{ritmo_anual}/año)"
            else:
                accion = "Meta alcanzada / Cumplida"

        filas.append(
            {
                "Indicador": ETIQUETAS_VARIABLES.get(col, col),
                "Variable Técnica": col,
                "Valor de Partida": val_actual,
                "Meta de Transición": val_meta,
                "Brecha Estructural": diff,
                "Ritmo Requerido": accion,
            }
        )

    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Encabezado Principal de Producto
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="app-header">
    <div class="app-kicker">UNAH Campus Comayagua · Analítica Regional</div>
    <h1 class="app-title">🎯 Calculadora de Metas Socioeconómicas</h1>
    <p class="app-subtitle">
        Pronóstico longitudinal del IDH (&gt; 2023), cuantificación de brechas estructurales y
        simulación de metas de desarrollo en Centroamérica a escala nacional, grupal y regional.
    </p>
    <div class="app-authors" style="margin-top: 0.9rem; padding-top: 0.65rem; border-top: 1px solid rgba(255, 255, 255, 0.22); font-size: 0.88rem; font-weight: 600; color: #CCFBF1;">
        Cristopher Alexander Flores Miranda &nbsp;·&nbsp; Angel Gabriel Zavala Padilla
    </div>
</div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Carga y verificación de artefactos
# ---------------------------------------------------------------------------
bundle, metadata, estado_carga, detalle_error = cargar_artefactos()

if estado_carga == "missing_pkl":
    st.error("⚠️ No se encontró el archivo **`modelo_idh_centroamerica.pkl`** en la carpeta raíz del proyecto.")
    st.info(
        "Asegúrate de colocar en la misma carpeta que `app.py` los siguientes archivos:\n"
        "- `modelo_idh_centroamerica.pkl`\n"
        "- `model_metadata.json`\n"
        "- `centroamerica.csv`"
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
    st.warning("Por favor agrega **`centroamerica.csv`** a la carpeta del proyecto para habilitar el sistema.")
    st.stop()

df_model = preparar_dataset(df_raw, bundle)
numeric_features = bundle["numeric_features"]
mapeo_desarrollo = bundle["mapeo_desarrollo"]
perfil_clusters = bundle["perfil_clusters"]

# ---------------------------------------------------------------------------
# Barra Lateral: Panel de Control
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <p class="sidebar-brand-title">⚙️ Configuración del Escenario</p>
        <p class="sidebar-brand-sub">Alcance territorial y horizonte temporal</p>
    </div>
    """,
    unsafe_allow_html=True,
)

paises_disponibles = sorted(df_model["country_name"].unique().tolist())
anio_max_dataset = int(df_model["year"].max())

alcance_prediccion = st.sidebar.radio(
    "1. Alcance del pronóstico:",
    options=[
        "País individual",
        "Grupo de países",
        "Regional (Centroamérica)",
    ],
    index=0,
    help="Elige si deseas pronosticar un solo país, un subgrupo de países o toda Centroamérica.",
)

if alcance_prediccion == "País individual":
    idx_default_pais = paises_disponibles.index("Honduras") if "Honduras" in paises_disponibles else 0
    pais_sel = st.sidebar.selectbox("Selecciona el país:", paises_disponibles, index=idx_default_pais)
    paises_objetivo = [pais_sel]
    nombre_entidad = pais_sel
    etiqueta_corto = pais_sel
elif alcance_prediccion == "Grupo de países":
    preset_sel = st.sidebar.selectbox(
        "Subregión / Grupo rápido:",
        options=list(GRUPOS_PREDEFINIDOS.keys()),
        index=0,
    )
    if GRUPOS_PREDEFINIDOS[preset_sel] is not None:
        default_grupo = [p for p in GRUPOS_PREDEFINIDOS[preset_sel] if p in paises_disponibles]
    else:
        default_grupo = [p for p in ["Guatemala", "Honduras", "El Salvador"] if p in paises_disponibles]

    paises_objetivo = st.sidebar.multiselect(
        "Países incluidos en el grupo:",
        options=paises_disponibles,
        default=default_grupo,
    )
    if not paises_objetivo:
        st.warning("⚠️ Selecciona al menos un país en el panel lateral para generar el pronóstico del grupo.")
        st.stop()
    nombre_entidad = f"Grupo ({', '.join(paises_objetivo)})"
    etiqueta_corto = f"Grupo ({len(paises_objetivo)} países)"
else:
    paises_objetivo = list(paises_disponibles)
    nombre_entidad = "Región Centroamericana (7 países)"
    etiqueta_corto = "Centroamérica (Regional)"
    st.sidebar.caption(f"Integrantes: {', '.join(paises_objetivo)}")

anios_comunes = sorted(
    set.intersection(
        *(set(df_model[df_model["country_name"] == p]["year"].unique()) for p in paises_objetivo)
    ),
    reverse=True,
)
anio_seleccionado = st.sidebar.selectbox(
    "2. Año base histórico:",
    options=anios_comunes,
    index=0,
)

anio_min_pronostico = max(anio_max_dataset + 1, int(anio_seleccionado) + 1)
opciones_anios_futuros = list(range(anio_min_pronostico, 2051))
anio_default_pronostico = min(max(2030, anio_min_pronostico), 2050)
idx_default_pronostico = (
    opciones_anios_futuros.index(anio_default_pronostico)
    if anio_default_pronostico in opciones_anios_futuros
    else 0
)

def _formatear_anio_pronostico(anio_opt: int) -> str:
    diff_h = anio_opt - int(anio_seleccionado)
    sufijo_tiempo = f"+{diff_h} año" if diff_h == 1 else f"+{diff_h} años"
    hitos = {
        2027: "Corto plazo",
        2030: "Agenda 2030",
        2040: "Mediano plazo",
        2050: "Largo plazo",
    }
    if anio_opt in hitos:
        return f"{anio_opt} ({sufijo_tiempo} · {hitos[anio_opt]})"
    return f"{anio_opt} ({sufijo_tiempo})"

anio_prediccion = st.sidebar.selectbox(
    f"3. Año a pronosticar (> {anio_max_dataset}):",
    options=opciones_anios_futuros,
    index=idx_default_pronostico,
    format_func=_formatear_anio_pronostico,
    help=f"Selecciona un año futuro superior a {anio_max_dataset} para proyectar el escenario.",
)
horizonte_anios = int(anio_prediccion - anio_seleccionado)

df_hist_entidad, df_tray_tendencial, df_detalle_paises = construir_escenario_multinivel(
    df_model=df_model,
    _bundle=bundle,
    paises_objetivo=paises_objetivo,
    anio_base=int(anio_seleccionado),
    anio_objetivo=int(anio_prediccion),
    valores_finales_usuario=None,
)

registro_base = df_tray_tendencial.iloc[0]
registro_tendencial_objetivo = df_tray_tendencial.iloc[-1]

st.sidebar.markdown("---")
st.sidebar.subheader(f"📌 Resumen: {etiqueta_corto}")
st.sidebar.metric(f"IDH Base ({anio_seleccionado})", f"{registro_base['IDH']:.4f}")
delta_tend = round(float(registro_tendencial_objetivo["IDH"]) - float(registro_base["IDH"]), 4)
st.sidebar.metric(
    f"Pronóstico Tendencial ({anio_prediccion})",
    f"{registro_tendencial_objetivo['IDH']:.4f}",
    delta=f"{delta_tend:+.4f} en {horizonte_anios} año(s)",
)
st.sidebar.write(f"**Nivel Base ({anio_seleccionado}):** `{registro_base['KMeans']}`")
st.sidebar.write(f"**Pronóstico SVM ({anio_prediccion}):** `{registro_tendencial_objetivo['SVM']}`")
if len(paises_objetivo) > 1:
    st.sidebar.caption(
        f"Población acumulada ({anio_prediccion}): {registro_tendencial_objetivo['Poblacion_Acumulada_M']:.2f} M hab."
    )
st.sidebar.caption(f"Clasificación PNUD {anio_prediccion}: {categoria_pnud(registro_tendencial_objetivo['IDH'])}")
st.sidebar.markdown("---")
st.sidebar.caption("Cristopher Alexander Flores Miranda · Angel Gabriel Zavala Padilla")


# ---------------------------------------------------------------------------
# Navegación Principal por Pestañas
# ---------------------------------------------------------------------------
tab_sim, tab_metas, tab_eda, tab_info = st.tabs(
    [
        f"🔮 Pronóstico {etiqueta_corto} ({anio_prediccion})",
        "🎯 Brechas y Metas de Transición",
        "📈 Explorador Regional (1990–2023)",
        "🧪 Ficha Técnica y Métricas ML",
    ]
)

# ===========================================================================
# PESTAÑA 1: PRONÓSTICO FUTURO (> 2023) Y SIMULADOR POR PAÍS / GRUPO / REGIÓN
# ===========================================================================
with tab_sim:
    st.markdown(
        f"""
        <div class="section-header">
            <h3>Pronóstico Multidimensional — {nombre_entidad} ({anio_prediccion})</h3>
            <p>
                Horizonte de proyección: <strong>+{horizonte_anios} año{'s' if horizonte_anios > 1 else ''}</strong>
                desde el año base <strong>{anio_seleccionado}</strong>.
                {'Consolidación ponderada por población.' if len(paises_objetivo) > 1 else 'Ajusta los indicadores para evaluar escenarios de política pública.'}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    modo_init = st.radio(
        "Punto de partida para los indicadores del año pronosticado:",
        options=[
            f"Proyección tendencial automática al año {anio_prediccion} (editable)",
            f"Mantener valores del año base {anio_seleccionado} (editable)",
        ],
        horizontal=True,
    )
    usar_proyeccion = modo_init.startswith("Proyección tendencial")
    fuente_inicial = registro_tendencial_objetivo if usar_proyeccion else registro_base

    valores_simulados = {}
    clave_estado = (
        f"{alcance_prediccion}_{'_'.join(paises_objetivo)}_{anio_seleccionado}_{anio_prediccion}_"
        f"{'proy' if usar_proyeccion else 'base'}"
    )

    # Cuadrícula 2x2 simétrica por dimensiones (5 controles por columna)
    fila_top_1, fila_top_2 = st.columns(2, gap="medium")

    with fila_top_1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="dim-header">
                    <span class="dim-header-title">🎓 Dimensión Educativa</span>
                    <span class="dim-header-tag">3 indicadores</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            valores_simulados["Expected Years of Schooling (years)"] = st.slider(
                ETIQUETAS_VARIABLES["Expected Years of Schooling (years)"],
                min_value=4.0,
                max_value=18.0,
                value=float(np.clip(fuente_inicial["Expected Years of Schooling (years)"], 4.0, 18.0)),
                step=0.1,
                key=f"eys_{clave_estado}",
            )
            valores_simulados["Mean Years of Schooling (years)"] = st.slider(
                ETIQUETAS_VARIABLES["Mean Years of Schooling (years)"],
                min_value=1.0,
                max_value=15.0,
                value=float(np.clip(fuente_inicial["Mean Years of Schooling (years)"], 1.0, 15.0)),
                step=0.1,
                key=f"mys_{clave_estado}",
            )
            valores_simulados["Population with at least some secondary education (% ages 25 and older)"] = st.slider(
                ETIQUETAS_VARIABLES["Population with at least some secondary education (% ages 25 and older)"],
                min_value=5.0,
                max_value=100.0,
                value=float(np.clip(fuente_inicial["Population with at least some secondary education (% ages 25 and older)"], 5.0, 100.0)),
                step=0.5,
                key=f"sec_{clave_estado}",
            )

    with fila_top_2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="dim-header">
                    <span class="dim-header-title">🏥 Dimensión de Salud</span>
                    <span class="dim-header-tag">3 indicadores</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            valores_simulados["Life Expectancy at Birth (years)"] = st.slider(
                ETIQUETAS_VARIABLES["Life Expectancy at Birth (years)"],
                min_value=50.0,
                max_value=85.0,
                value=float(np.clip(fuente_inicial["Life Expectancy at Birth (years)"], 50.0, 85.0)),
                step=0.2,
                key=f"leb_{clave_estado}",
            )
            valores_simulados["Maternal Mortality Ratio (deaths per 100,000 live births)"] = st.slider(
                ETIQUETAS_VARIABLES["Maternal Mortality Ratio (deaths per 100,000 live births)"],
                min_value=5.0,
                max_value=300.0,
                value=float(np.clip(fuente_inicial["Maternal Mortality Ratio (deaths per 100,000 live births)"], 5.0, 300.0)),
                step=1.0,
                key=f"mmr_{clave_estado}",
            )
            valores_simulados["Adolescent Birth Rate (births per 1,000 women ages 15-19)"] = st.slider(
                ETIQUETAS_VARIABLES["Adolescent Birth Rate (births per 1,000 women ages 15-19)"],
                min_value=10.0,
                max_value=160.0,
                value=float(np.clip(fuente_inicial["Adolescent Birth Rate (births per 1,000 women ages 15-19)"], 10.0, 160.0)),
                step=0.5,
                key=f"abr_{clave_estado}",
            )

    fila_bot_1, fila_bot_2 = st.columns(2, gap="medium")

    with fila_bot_1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="dim-header">
                    <span class="dim-header-title">💰 Economía y Demografía</span>
                    <span class="dim-header-tag">2 indicadores</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            valores_simulados["Gross National Income Per Capita (2021 PPP$)"] = st.slider(
                ETIQUETAS_VARIABLES["Gross National Income Per Capita (2021 PPP$)"],
                min_value=1000.0,
                max_value=45000.0,
                value=float(np.clip(fuente_inicial["Gross National Income Per Capita (2021 PPP$)"], 1000.0, 45000.0)),
                step=250.0,
                key=f"gni_{clave_estado}",
            )
            etiqueta_pop = (
                "Población Total del País (millones)"
                if len(paises_objetivo) == 1
                else ETIQUETAS_VARIABLES["Population, total (millions)"]
            )
            valores_simulados["Population, total (millions)"] = st.number_input(
                etiqueta_pop,
                min_value=0.1,
                max_value=50.0,
                value=float(round(fuente_inicial["Population, total (millions)"], 3)),
                step=0.1,
                key=f"pop_{clave_estado}",
            )

    with fila_bot_2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="dim-header">
                    <span class="dim-header-title">🌱 Dimensión Ambiental</span>
                    <span class="dim-header-tag">2 indicadores</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            valores_simulados["Carbon dioxide emissions per capita (production) (tonnes)"] = st.slider(
                ETIQUETAS_VARIABLES["Carbon dioxide emissions per capita (production) (tonnes)"],
                min_value=0.1,
                max_value=6.0,
                value=float(np.clip(fuente_inicial["Carbon dioxide emissions per capita (production) (tonnes)"], 0.1, 6.0)),
                step=0.05,
                key=f"co2_{clave_estado}",
            )
            valores_simulados["Material footprint per capita (tonnes)"] = st.slider(
                ETIQUETAS_VARIABLES["Material footprint per capita (tonnes)"],
                min_value=1.0,
                max_value=25.0,
                value=float(np.clip(fuente_inicial["Material footprint per capita (tonnes)"], 1.0, 25.0)),
                step=0.2,
                key=f"mat_{clave_estado}",
            )

    # Evaluación del escenario final en anio_prediccion
    eval_final = evaluar_vector_ml(valores_simulados, bundle)
    clases_svm = bundle["svm_model"].classes_
    probs_svm = eval_final["probs_svm"]
    delta_idh = round(eval_final["IDH"] - float(registro_base["IDH"]), 4)

    _, df_trayectoria_final, _ = construir_escenario_multinivel(
        df_model=df_model,
        _bundle=bundle,
        paises_objetivo=paises_objetivo,
        anio_base=int(anio_seleccionado),
        anio_objetivo=int(anio_prediccion),
        valores_finales_usuario=valores_simulados,
    )

    st.markdown("---")
    st.markdown(
        f"""
        <div class="section-header">
            <h3>📊 Resultados del Pronóstico ({etiqueta_corto}) — Año {anio_prediccion}</h3>
            <p>Dictamen integrado del índice PNUD y los modelos predictivos</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        label=f"IDH Pronosticado ({anio_prediccion})",
        value=f"{eval_final['IDH']:.4f}",
        delta=f"{delta_idh:+.4f} vs {anio_seleccionado}",
    )
    m2.metric(
        label=f"Clasificación SVM ({anio_prediccion})",
        value=eval_final["SVM"],
        delta=f"Confianza: {eval_final['Confianza_SVM']:.1f}%",
    )
    m3.metric(
        label=f"Árbol de Decisión ({anio_prediccion})",
        value=eval_final["Arbol_Decision"],
    )
    m4.metric(
        label=f"Centroide K-Means ({anio_prediccion})",
        value=eval_final["KMeans"],
    )

    nivel_base_str = str(registro_base["KMeans"])
    transiciones = df_trayectoria_final[df_trayectoria_final["SVM"] != nivel_base_str]
    if not transiciones.empty:
        anio_cruce = int(transiciones.iloc[0]["year"])
        nuevo_nivel = transiciones.iloc[0]["SVM"]
        st.success(
            f"🚀 **Cambio de categoría pronosticado:** Bajo este escenario, **{etiqueta_corto}** pasaría de "
            f"**{nivel_base_str}** a **{nuevo_nivel}** en el año **{anio_cruce}**."
        )
    else:
        st.info(
            f"📌 **Continuidad estructural:** Entre {anio_seleccionado} y {anio_prediccion}, **{etiqueta_corto}** "
            f"se mantiene dentro del segmento **{eval_final['SVM']}** (variación de IDH: **{delta_idh:+.4f}**)."
        )

    # Gráfico longitudinal (ajustado para móvil y escritorio)
    fig_proj, ax_proj = plt.subplots(figsize=(9.5, 4.5))
    ax_proj.axvspan(anio_seleccionado, anio_prediccion, color="#0D9488", alpha=0.06, label="Horizonte de Pronóstico")

    ax_proj.plot(
        df_hist_entidad["year"],
        df_hist_entidad["IDH"],
        marker="o",
        markersize=4,
        linewidth=2.3,
        color=PALETA_EJECUTIVA["primario"],
        label=f"Histórico {etiqueta_corto} ({int(df_hist_entidad['year'].min())}–{anio_seleccionado})",
    )
    ax_proj.plot(
        df_trayectoria_final["year"],
        df_trayectoria_final["IDH"],
        linestyle="--",
        marker="o",
        markersize=5,
        linewidth=2.5,
        color=PALETA_EJECUTIVA["acento"],
        label=f"Pronóstico {etiqueta_corto} ({anio_seleccionado}–{anio_prediccion})",
    )

    if len(paises_objetivo) > 1:
        for idx_p, p_item in enumerate(paises_objetivo):
            df_p_sub = df_detalle_paises[df_detalle_paises["country_name"] == p_item]
            ax_proj.plot(
                df_p_sub["year"],
                df_p_sub["IDH"],
                linestyle=":",
                linewidth=1.15,
                alpha=0.6,
                color=PALETA_PAISES[idx_p % len(PALETA_PAISES)],
                label=f"{p_item} (tendencia)",
            )

    ax_proj.scatter(
        [anio_prediccion],
        [eval_final["IDH"]],
        color=PALETA_EJECUTIVA["peligro"],
        edgecolors="white",
        linewidths=1.5,
        s=130,
        zorder=5,
        label=f"Meta {anio_prediccion}: {eval_final['IDH']:.4f}",
    )

    for umbral, etiqueta_u, color_u in [
        (0.550, "Umbral Medio (0.550)", "#D97706"),
        (0.700, "Umbral Alto (0.700)", "#0D9488"),
        (0.800, "Umbral Muy Alto (0.800)", "#1E3A8A"),
    ]:
        ax_proj.axhline(umbral, linestyle="-.", linewidth=0.95, color=color_u, alpha=0.8, label=etiqueta_u)

    ax_proj.set_title(
        f"Evolución Histórica y Pronóstico del IDH\n{etiqueta_corto} (1990–{anio_prediccion})",
        fontweight="bold",
        fontsize=11,
        pad=12,
    )
    ax_proj.set_xlabel("Año", fontweight="semibold", labelpad=6)
    ax_proj.set_ylabel("IDH (0 – 1)", fontweight="semibold", labelpad=6)
    ax_proj.set_ylim(0.42, 0.90)
    ax_proj.legend(
        bbox_to_anchor=(0.5, -0.22),
        loc="upper center",
        ncol=2,
        frameon=True,
        fontsize=8.5,
    )
    fig_proj.tight_layout()
    st.pyplot(fig_proj, use_container_width=True)
    plt.close(fig_proj)

    if len(paises_objetivo) > 1:
        st.markdown(f"#### 🌐 Desglose Individual por País Integrante ({anio_seleccionado} vs. {anio_prediccion})")
        filas_paises_resumen = []
        for p_item in paises_objetivo:
            df_p_sub = df_detalle_paises[df_detalle_paises["country_name"] == p_item].sort_values("year")
            r_ini = df_p_sub.iloc[0]
            r_fin = df_p_sub.iloc[-1]
            filas_paises_resumen.append(
                {
                    "País": p_item,
                    f"IDH ({anio_seleccionado})": round(float(r_ini["IDH"]), 4),
                    f"IDH Pronosticado ({anio_prediccion})": round(float(r_fin["IDH"]), 4),
                    "Variación IDH": f"{float(r_fin['IDH']) - float(r_ini['IDH']):+.4f}",
                    f"Nivel ({anio_seleccionado})": r_ini["KMeans"],
                    f"SVM ({anio_prediccion})": r_fin["SVM"],
                    f"Árbol ({anio_prediccion})": r_fin["Arbol_Decision"],
                }
            )
        df_resumen_integrantes = pd.DataFrame(filas_paises_resumen).sort_values(
            by=f"IDH Pronosticado ({anio_prediccion})", ascending=False
        )
        st.dataframe(df_resumen_integrantes, use_container_width=True, hide_index=True)

    col_g1, col_g2 = st.columns(2, gap="large")

    with col_g1:
        df_sub = pd.DataFrame(
            {
                "Dimensión": ["Salud", "Educación", "Ingresos", "IDH Global"],
                "Base": [
                    registro_base["Índice de Salud"],
                    registro_base["Índice de Educación"],
                    registro_base["Índice de Ingresos"],
                    registro_base["IDH"],
                ],
                "Pronóstico": [
                    eval_final["Índice de Salud"],
                    eval_final["Índice de Educación"],
                    eval_final["Índice de Ingresos"],
                    eval_final["IDH"],
                ],
            }
        )
        fig_sub, ax_sub = plt.subplots(figsize=(6, 4.1))
        x_idx = np.arange(len(df_sub))
        width = 0.34
        b1 = ax_sub.bar(
            x_idx - width / 2,
            df_sub["Base"],
            width,
            label=f"Base ({anio_seleccionado})",
            color="#94A3B8",
            edgecolor="none",
        )
        b2 = ax_sub.bar(
            x_idx + width / 2,
            df_sub["Pronóstico"],
            width,
            label=f"Pronóstico ({anio_prediccion})",
            color=PALETA_EJECUTIVA["secundario"],
            edgecolor="none",
        )
        for bars_grp in (b1, b2):
            for bar in bars_grp:
                h = bar.get_height()
                ax_sub.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.018,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="semibold",
                    color="#1E293B",
                )
        ax_sub.set_xticks(x_idx)
        ax_sub.set_xticklabels(df_sub["Dimensión"], fontweight="semibold")
        ax_sub.set_ylim(0, 1.12)
        ax_sub.set_ylabel("Valor del Índice (0 - 1)", fontweight="semibold")
        ax_sub.set_title(f"Subíndices del IDH: {anio_seleccionado} vs. {anio_prediccion}", fontweight="bold", pad=10)
        ax_sub.legend(frameon=True)
        plt.tight_layout()
        st.pyplot(fig_sub, use_container_width=True)
        plt.close(fig_sub)

    with col_g2:
        df_probs = pd.DataFrame({"Nivel de Desarrollo": clases_svm, "Probabilidad (%)": probs_svm * 100})
        orden_niveles = ["Desarrollo Bajo", "Desarrollo Medio", "Desarrollo Alto"]
        df_probs["Nivel de Desarrollo"] = pd.Categorical(df_probs["Nivel de Desarrollo"], categories=orden_niveles, ordered=True)
        df_probs = df_probs.sort_values("Nivel de Desarrollo")

        fig_prob, ax_prob = plt.subplots(figsize=(6, 4.1))
        colores_bar = [PALETA_EJECUTIVA["peligro"], PALETA_EJECUTIVA["alerta"], PALETA_EJECUTIVA["acento"]]
        bars = ax_prob.barh(df_probs["Nivel de Desarrollo"], df_probs["Probabilidad (%)"], color=colores_bar, height=0.55)
        ax_prob.set_xlim(0, 115)
        ax_prob.set_xlabel("Probabilidad Estimada (%)", fontweight="semibold")
        ax_prob.set_title(f"Distribución de Confianza SVM — Año {anio_prediccion}", fontweight="bold", pad=10)
        for bar in bars:
            w = bar.get_width()
            ax_prob.text(
                w + 1.8,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.1f}%",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#1E293B",
            )
        plt.tight_layout()
        st.pyplot(fig_prob, use_container_width=True)
        plt.close(fig_prob)

    with st.expander(f"📋 Ver serie pronosticada año por año ({anio_seleccionado}–{anio_prediccion})"):
        cols_tabla_tray = ["year", "IDH", "SVM", "Confianza_SVM", "Arbol_Decision", "KMeans"]
        df_tray_vista = df_trayectoria_final[cols_tabla_tray].rename(
            columns={
                "year": "Año",
                "IDH": "IDH Estimado",
                "SVM": "Clasificación SVM",
                "Confianza_SVM": "Confianza SVM (%)",
                "Arbol_Decision": "Árbol de Decisión",
                "KMeans": "Segmento K-Means",
            }
        )
        st.dataframe(df_tray_vista, use_container_width=True, hide_index=True)

        csv_tray = df_trayectoria_final.to_csv(index=False).encode("utf-8-sig")
        slug_entidad = etiqueta_corto.lower().replace(" ", "_").replace("(", "").replace(")", "")
        st.download_button(
            label=f"📥 Descargar Pronóstico {etiqueta_corto} ({anio_seleccionado}–{anio_prediccion}) en CSV",
            data=csv_tray,
            file_name=f"pronostico_idh_{slug_entidad}_{anio_seleccionado}_{anio_prediccion}.csv",
            mime="text/csv",
        )

# ===========================================================================
# PESTAÑA 2: CALCULADORA DE BRECHAS Y METAS DE TRANSICIÓN
# ===========================================================================
with tab_metas:
    st.markdown(
        f"""
        <div class="section-header">
            <h3>🎯 Calculadora de Brechas Estructurales — {etiqueta_corto}</h3>
            <p>
                Cuantificación de metas al año <strong>{anio_prediccion}</strong>
                (horizonte de <strong>{horizonte_anios} año{'s' if horizonte_anios > 1 else ''}</strong>)
                respecto a los centroides de referencia K-Means.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    punto_referencia_brecha = st.radio(
        "Evaluar brechas desde:",
        options=[
            f"Año base histórico ({anio_seleccionado})",
            f"Escenario pronosticado para {anio_prediccion}",
        ],
        horizontal=True,
    )

    if punto_referencia_brecha.startswith("Año base"):
        serie_eval = registro_base
        anio_ref_str = str(anio_seleccionado)
        nivel_actual = registro_base["KMeans"]
    else:
        ultima_fila_proj = df_trayectoria_final.iloc[-1]
        serie_eval = ultima_fila_proj
        anio_ref_str = str(anio_prediccion)
        nivel_actual = ultima_fila_proj["KMeans"]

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
        f"**Diagnóstico ({anio_ref_str}):** **{etiqueta_corto}** se ubica en el segmento **{nivel_actual}** "
        f"(IDH = **{serie_eval['IDH']:.4f}**). La tabla muestra la brecha hacia el perfil promedio de "
        f"**{nivel_objetivo_sel}** y el ritmo anual necesario en un horizonte de **{horizonte_anios} año(s)**."
    )

    df_brechas = generar_tabla_brechas(
        serie_eval,
        perfil_clusters,
        mapeo_desarrollo,
        nivel_objetivo_sel,
        horizonte_anios=horizonte_anios,
    )
    st.dataframe(
        df_brechas[["Indicador", "Valor de Partida", "Meta de Transición", "Brecha Estructural", "Ritmo Requerido"]],
        use_container_width=True,
        hide_index=True,
    )

    csv_brechas = df_brechas.to_csv(index=False).encode("utf-8-sig")
    slug_entidad = etiqueta_corto.lower().replace(" ", "_").replace("(", "").replace(")", "")
    st.download_button(
        label="📥 Descargar Plan de Metas e Indicadores (CSV)",
        data=csv_brechas,
        file_name=f"metas_idh_{slug_entidad}_{anio_ref_str}_a_{anio_prediccion}.csv",
        mime="text/csv",
    )

# ===========================================================================
# PESTAÑA 3: EXPLORADOR REGIONAL Y SERIES HISTÓRICAS (1990–2023)
# ===========================================================================
with tab_eda:
    st.markdown(
        """
        <div class="section-header">
            <h3>📈 Análisis Longitudinal y Perfiles de Desarrollo (1990–2023)</h3>
            <p>Comparativa histórica regional y perfiles promedio extraídos por clustering K-Means</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        paises_graf = st.multiselect(
            "Selecciona los países a comparar:",
            paises_disponibles,
            default=paises_objetivo,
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
        fig_ts, ax_ts = plt.subplots(figsize=(10.5, 4.5))
        sns.lineplot(
            data=df_filtrado,
            x="year",
            y=ind_graf,
            hue="country_name",
            palette=PALETA_PAISES[: len(paises_graf)],
            marker="o",
            markersize=4,
            linewidth=2,
            ax=ax_ts,
        )
        ax_ts.set_title(
            f"Evolución Histórica:\n{ETIQUETAS_VARIABLES.get(ind_graf, ind_graf)}",
            fontweight="bold",
            fontsize=11,
            pad=12,
        )
        ax_ts.set_xlabel("Año", fontweight="semibold", labelpad=6)
        ax_ts.set_ylabel(ETIQUETAS_VARIABLES.get(ind_graf, ind_graf), fontweight="semibold", labelpad=6)
        ax_ts.legend(
            title="País",
            bbox_to_anchor=(0.5, -0.22),
            loc="upper center",
            ncol=2,
            frameon=True,
            fontsize=8.5,
        )
        fig_ts.tight_layout()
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
    st.markdown(
        """
        <div class="section-header">
            <h3>🧪 Arquitectura Híbrida de Machine Learning y Validación</h3>
            <p>Especificaciones metodológicas y métricas de desempeño en entrenamiento y validación cruzada</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        El sistema integra **proyección temporal futura (> 2023)** a escala de **país, grupo subregional o región**,
        **aprendizaje no supervisado** y **aprendizaje supervisado** sobre un panel longitudinal de 7 países
        centroamericanos (1990–2023):
        1. **Pronóstico Temporal Multinivel (País / Grupo / Región):** Proyecta los 10 indicadores socioeconómicos
           desde el año base hasta el año futuro seleccionado (`2024–2050`) mediante tendencias amortiguadas por país
           y consolidación ponderada por población para grupos o toda Centroamérica.
        2. **Segmentación Estructural (K-Means, K=3):** Agrupa los registros estandarizados en tres niveles de desarrollo
           (*Desarrollo Bajo*, *Desarrollo Medio* y *Desarrollo Alto*) para extraer centroides de referencia y calcular
           brechas estructurales y ritmos anuales de cierre.
        3. **Clasificación Supervisada (SVM con kernel RBF y Árbol de Decisión):** Evalúan cada escenario futuro para
           dictaminar el nivel de desarrollo resultante en el año pronosticado.
        4. **Cálculo Normativo del IDH (PNUD):** Evalúa en paralelo la media geométrica oficial de salud, educación e ingresos.
        """
    )

    if metadata and "metricas_validacion" in metadata:
        mv = metadata["metricas_validacion"]
        st.markdown("##### Métricas de Segmentación No Supervisada (K-Means)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Coeficiente de Silueta", f"{mv.get('kmeans_silueta', 'N/A')}")
        c2.metric("Índice Calinski-Harabasz", f"{mv.get('kmeans_calinski_harabasz', 'N/A')}")
        c3.metric("Índice Davies-Bouldin", f"{mv.get('kmeans_davies_bouldin', 'N/A')}")

        st.markdown("##### Métricas de Clasificación Supervisada (SVM y Árbol de Decisión)")
        c4, c5, c6, c7 = st.columns(4)
        c4.metric("Accuracy Test — SVM (RBF)", f"{mv.get('svm_accuracy_test', 0)*100:.2f}%")
        c5.metric("CV 5-Folds — SVM (RBF)", f"{mv.get('svm_cv_mean', 0)*100:.2f}%")
        c6.metric("Accuracy Test — Árbol", f"{mv.get('dt_accuracy_test', 0)*100:.2f}%")
        c7.metric("CV 5-Folds — Árbol", f"{mv.get('dt_cv_mean', 0)*100:.2f}%")
    else:
        st.info("Coloca `model_metadata.json` en la raíz del repositorio para visualizar aquí las métricas registradas.")

    st.markdown("---")
    st.caption("Cristopher Alexander Flores Miranda · Angel Gabriel Zavala Padilla")
