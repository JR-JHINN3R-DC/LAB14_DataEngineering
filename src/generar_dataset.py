# ============================================
# LABORATORIO 14
# Business Intelligence & Big Data
# Caso: Predicción de Enfermedades
# Autor: JHINN3R
# Registros: 3454
# Semilla: 454
# ============================================

import numpy as np
import pandas as pd

# ============================================
# CONFIGURACIÓN
# ============================================

N = 3454
SEMILLA = 454

np.random.seed(SEMILLA)

# ============================================
# GENERACIÓN DE VARIABLES BASE
# ============================================

edad = np.random.randint(18, 81, N)

peso = np.random.normal(72, 15, N).round(1)

estatura = np.random.normal(1.68, 0.09, N).round(2)

glucosa = np.random.normal(110, 30, N).round()

presion = np.random.normal(120, 15, N).round()

actividad = np.random.choice(
    ["Baja", "Media", "Alta"],
    size=N,
    p=[0.30, 0.45, 0.25]
)

azucar = np.random.choice(
    ["Bajo", "Moderado", "Alto"],
    size=N,
    p=[0.25, 0.50, 0.25]
)

antecedentes = np.random.choice(
    ["Si", "No"],
    size=N,
    p=[0.35, 0.65]
)

# ============================================
# VARIABLES DERIVADAS
# ============================================

imc = (peso / (estatura ** 2)).round(2)

riesgo_metabolico = np.where(
    (glucosa > 126) & (presion > 140),
    "Alto",
    np.where(glucosa > 110, "Medio", "Bajo")
)

estilo_vida = np.where(
    (actividad == "Alta") & (azucar == "Bajo"),
    "Saludable",
    np.where(
        (actividad == "Media"),
        "Regular",
        "Poco Saludable"
    )
)

# ============================================
# VARIABLE OBJETIVO
# ============================================

riesgo = (
    (glucosa > 126).astype(int) +
    (imc > 30).astype(int) +
    (edad > 50).astype(int) +
    (antecedentes == "Si").astype(int)
)

diabetes = np.where(riesgo >= 2, 1, 0)

# ============================================
# DATAFRAME
# ============================================

df = pd.DataFrame({
    "Edad": edad,
    "Peso": peso,
    "Estatura": estatura,
    "Glucosa": glucosa,
    "Presion": presion,
    "Actividad": actividad,
    "Consumo_Azucar": azucar,
    "Antecedentes": antecedentes,
    "IMC": imc,
    "Riesgo_Metabolico": riesgo_metabolico,
    "Estilo_Vida": estilo_vida,
    "Diabetes": diabetes
})

# ============================================
# GUARDAR DATASET
# ============================================

df.to_csv("data/raw/dataset_personal.csv", index=False)

print("=" * 50)
print("DATASET GENERADO CORRECTAMENTE")
print("=" * 50)
print(df.head())
print()
print(df.info())
print()
print(df["Diabetes"].value_counts())