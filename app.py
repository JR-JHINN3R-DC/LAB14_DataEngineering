import streamlit as st
import pandas as pd
import plotly.express as px

# ============================================
# CONFIGURACIÓN
# ============================================

st.set_page_config(
    page_title="Dashboard Predicción de Diabetes",
    page_icon="🏥",
    layout="wide"
)

# ============================================
# CARGAR DATOS
# ============================================

df = pd.read_csv("data/processed/dataset_limpio.csv")
metricas = pd.read_csv("data/processed/metricas_modelos.csv")

# ============================================
# TÍTULO
# ============================================

st.title("🏥 Dashboard Analítico - Predicción de Diabetes")

st.markdown("---")

# ============================================
# KPIs
# ============================================

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.metric("Pacientes", len(df))

with k2:
    st.metric("Casos Diabetes", int(df["Diabetes"].sum()))

with k3:
    st.metric("Edad Promedio", round(df["Edad"].mean(),1))

with k4:
    st.metric("IMC Promedio", round(df["IMC"].mean(),2))

st.markdown("---")

# ============================================
# GRÁFICOS
# ============================================

col1,col2 = st.columns(2)

with col1:

    fig = px.histogram(
        df,
        x="Edad",
        title="Distribución de Edad"
    )

    st.plotly_chart(fig,use_container_width=True)

with col2:

    fig = px.box(
        df,
        y="IMC",
        title="Distribución del IMC"
    )

    st.plotly_chart(fig,use_container_width=True)

# ============================================

col3,col4 = st.columns(2)

with col3:

    fig = px.bar(
        df["Categoria_IMC"].value_counts().reset_index(),
        x="Categoria_IMC",
        y="count",
        title="Pacientes por Categoría IMC"
    )

    st.plotly_chart(fig,use_container_width=True)

with col4:

    fig = px.pie(
        df,
        names="Diabetes",
        title="Distribución Diabetes"
    )

    st.plotly_chart(fig,use_container_width=True)

st.markdown("---")

# ============================================
# MÉTRICAS MODELOS
# ============================================

st.subheader("📈 Comparación de Modelos")

st.dataframe(metricas,use_container_width=True)

st.markdown("---")

# ============================================
# STORYTELLING
# ============================================

st.subheader("📌 Hallazgos")

st.success("✔ Random Forest obtuvo el mejor desempeño.")

st.success("✔ La glucosa y el IMC presentan alta influencia en la predicción.")

st.success("✔ El porcentaje de pacientes con diabetes representa un grupo importante para campañas preventivas.")

st.markdown("---")

st.subheader("💡 Recomendaciones")

st.info("Realizar controles preventivos a pacientes con IMC elevado.")

st.info("Promover campañas de alimentación saludable.")

st.info("Utilizar el modelo predictivo para apoyar la toma de decisiones médicas.")