import pandas as pd

# ============================================
# EXTRACCIÓN
# ============================================

print("=" * 50)
print("INICIANDO PROCESO ETL")
print("=" * 50)

df = pd.read_csv("data/raw/dataset_personal.csv")

print(f"\nRegistros originales: {len(df)}")

# ============================================
# TRANSFORMACIÓN
# ============================================

# Eliminar registros duplicados
duplicados = df.duplicated().sum()
df = df.drop_duplicates()

print(f"Duplicados encontrados: {duplicados}")

# Revisar valores nulos
print("\nValores nulos por columna:")
print(df.isnull().sum())

# Crear categoría del IMC
df["Categoria_IMC"] = pd.cut(
    df["IMC"],
    bins=[0, 18.5, 25, 30, 100],
    labels=["Bajo Peso", "Normal", "Sobrepeso", "Obesidad"]
)

# Crear grupo de edad
df["Grupo_Edad"] = pd.cut(
    df["Edad"],
    bins=[18,30,45,60,80],
    labels=["Joven","Adulto","Maduro","Adulto Mayor"]
)

# ============================================
# CARGA
# ============================================

df.to_csv("data/processed/dataset_limpio.csv", index=False)

print("\nDataset limpio generado correctamente.")
print(f"Registros finales: {len(df)}")

print("\nPrimeras filas:")
print(df.head())