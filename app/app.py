import joblib
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# Configuración de la página
# ------------------------------------------------------------------
st.set_page_config(page_title="Predicción de abandono de clientes", page_icon="🏦", layout="centered")

RUTA_MODELO = "modelo_abandono.joblib"


@st.cache_resource
def cargar_modelo():
    return joblib.load(RUTA_MODELO)


artefacto = cargar_modelo()
pipe = artefacto["pipeline"]
UMBRAL = artefacto["umbral"]
metricas = artefacto["metricas"]
COLUMNAS = artefacto["columnas"]  # age, num_of_products, is_active_member, geography, gender, job_title

# Las listas de países, géneros y puestos salen del propio modelo (no se escriben a mano)
cat_encoder = pipe.named_steps["prep"].named_transformers_["cat"]
PAISES, GENEROS, PUESTOS = [list(c) for c in cat_encoder.categories_]


def calcular_scores(df_entrada: pd.DataFrame):
    """Devuelve el puntaje de riesgo (0-1) de cada fila."""
    return pipe.predict_proba(df_entrada[COLUMNAS])[:, 1]


def a_binario(serie: pd.Series) -> pd.Series:
    """Acepta 1/0, Sí/No, Si/No, True/False, Yes/No."""
    mapa = {"1": 1, "0": 0, "si": 1, "sí": 1, "no": 0, "true": 1, "false": 0, "yes": 1}
    return serie.astype(str).str.strip().str.lower().map(mapa)


# ------------------------------------------------------------------
# Encabezado
# ------------------------------------------------------------------
st.title("🏦 Predicción de abandono de clientes")
st.caption("Modelo Random Forest optimizado · Business Predictive Analytics (SI709) · Grupo 4")
st.info(
    f"Un cliente se clasifica como **riesgo alto** cuando su probabilidad de abandono "
    f"es mayor o igual a **{UMBRAL:.2f}**."
)

tab1, tab2 = st.tabs(["Cliente individual", "Cargar lista (CSV)"])

# ------------------------------------------------------------------
# TAB 1: cliente individual
# ------------------------------------------------------------------
with tab1:
    c1, c2 = st.columns(2)
    edad = c1.number_input("Edad", min_value=18, max_value=100, value=40, step=1)
    n_prod = c2.number_input("Número de productos contratados", min_value=1, max_value=4, value=1, step=1)

    c3, c4 = st.columns(2)
    pais = c3.selectbox("País", PAISES)
    genero = c4.selectbox("Género", GENEROS)

    puesto = st.selectbox("Puesto de trabajo", PUESTOS)
    activo = st.radio("¿Es miembro activo?", ["Sí", "No"], index=1, horizontal=True)

    if edad > 72:
        st.warning("El modelo se entrenó con clientes de 18 a 72 años; fuera de ese rango la predicción es menos fiable.")

    if st.button("Calcular riesgo", type="primary"):
        cliente = pd.DataFrame([{
            "age": edad,
            "num_of_products": n_prod,
            "is_active_member": 1 if activo == "Sí" else 0,
            "geography": pais,
            "gender": genero,
            "job_title": puesto,
        }])
        score = float(calcular_scores(cliente)[0])

        st.metric("Puntaje de riesgo (probabilidad estimada de abandono)", f"{score:.1%}")
        st.progress(min(max(score, 0.0), 1.0))
        st.caption("El puntaje sirve para ordenar y priorizar clientes; no es una probabilidad calibrada.")

        if score >= UMBRAL:
            st.error("Riesgo ALTO: se recomienda incluir al cliente en una campaña de retención.")
        else:
            st.success("Riesgo BAJO: no se requiere acción inmediata de retención.")

# ------------------------------------------------------------------
# TAB 2: carga masiva por CSV
# ------------------------------------------------------------------
with tab2:
    st.write("Sube un CSV con **una fila por cliente** y estas columnas:")
    st.code(", ".join(COLUMNAS))

    plantilla = pd.DataFrame([{
        "age": 52, "num_of_products": 1, "is_active_member": 0,
        "geography": PAISES[0], "gender": GENEROS[0], "job_title": PUESTOS[0],
    }])
    st.download_button(
        "Descargar plantilla CSV",
        plantilla.to_csv(index=False).encode("utf-8"),
        file_name="plantilla_clientes.csv",
        mime="text/csv",
    )

    archivo = st.file_uploader("Cargar lista de clientes", type=["csv"])

    if archivo is not None:
        try:
            df_in = pd.read_csv(archivo)
        except Exception as e:
            st.error(f"No se pudo leer el archivo: {e}")
            st.stop()

        df_in.columns = df_in.columns.str.strip()
        faltan = [c for c in COLUMNAS if c not in df_in.columns]
        if faltan:
            st.error(f"Faltan columnas en el CSV: {', '.join(faltan)}")
            st.stop()

        df_in["is_active_member"] = a_binario(df_in["is_active_member"])
        df_in["age"] = pd.to_numeric(df_in["age"], errors="coerce")
        df_in["num_of_products"] = pd.to_numeric(df_in["num_of_products"], errors="coerce")

        # Filas con datos inválidos o categorías que el modelo no conoce
        invalidas = df_in[COLUMNAS].isna().any(axis=1)
        invalidas |= ~df_in["geography"].isin(PAISES)
        invalidas |= ~df_in["gender"].isin(GENEROS)
        invalidas |= ~df_in["job_title"].isin(PUESTOS)
        if invalidas.any():
            st.warning(f"Se omitieron {int(invalidas.sum())} filas con datos vacíos o categorías no reconocidas.")
        df_ok = df_in.loc[~invalidas].copy()

        if df_ok.empty:
            st.error("No quedó ninguna fila válida para predecir.")
            st.stop()

        df_ok["puntaje_riesgo"] = calcular_scores(df_ok).round(4)
        df_ok["riesgo"] = df_ok["puntaje_riesgo"].apply(lambda s: "ALTO" if s >= UMBRAL else "BAJO")
        df_ok = df_ok.sort_values("puntaje_riesgo", ascending=False)

        m1, m2, m3 = st.columns(3)
        m1.metric("Clientes evaluados", f"{len(df_ok):,}")
        m2.metric("Riesgo alto", f"{(df_ok['riesgo'] == 'ALTO').sum():,}")
        m3.metric("% riesgo alto", f"{(df_ok['riesgo'] == 'ALTO').mean():.1%}")

        st.dataframe(df_ok, use_container_width=True, hide_index=True)

        st.download_button(
            "Descargar resultados (CSV)",
            df_ok.to_csv(index=False).encode("utf-8"),
            file_name="clientes_con_riesgo.csv",
            mime="text/csv",
        )

# ------------------------------------------------------------------
# Información del modelo
# ------------------------------------------------------------------
with st.expander("Rendimiento del modelo (conjunto de prueba)"):
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recall", f"{metricas['recall']:.2f}")
    k2.metric("Precisión", f"{metricas['precision']:.2f}")
    k3.metric("F1", f"{metricas['f1']:.2f}")
    k4.metric("AUC", f"{metricas['auc']:.2f}")
