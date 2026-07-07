import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# CARGAR DATASET
# ============================================

df = pd.read_csv("data/processed/dataset_limpio.csv")

# Crear carpeta para gráficos
os.makedirs("dashboard/graficos", exist_ok=True)

print("="*50)
print("ANÁLISIS EXPLORATORIO DE DATOS")
print("="*50)

# ============================================
# ESTADÍSTICAS DESCRIPTIVAS
# ============================================

print("\nESTADÍSTICAS DESCRIPTIVAS")
print(df.describe())

# ============================================
# HISTOGRAMA
# ============================================

plt.figure(figsize=(8,5))
plt.hist(df["Edad"], bins=15)
plt.title("Distribución de Edad")
plt.xlabel("Edad")
plt.ylabel("Frecuencia")
plt.tight_layout()
plt.savefig("dashboard/graficos/histograma_edad.png")
plt.close()

# ============================================
# BOXPLOT
# ============================================

plt.figure(figsize=(8,5))
plt.boxplot(df["IMC"])
plt.title("Boxplot del IMC")
plt.ylabel("IMC")
plt.tight_layout()
plt.savefig("dashboard/graficos/boxplot_imc.png")
plt.close()

# ============================================
# HEATMAP
# ============================================

numericas = df.select_dtypes(include=["int64","int32","float64"])

plt.figure(figsize=(8,6))
sns.heatmap(numericas.corr(), annot=True, cmap="Blues")
plt.title("Correlación entre Variables")
plt.tight_layout()
plt.savefig("dashboard/graficos/heatmap.png")
plt.close()

print("\nGráficos generados correctamente.")

print("\nUbicación:")
print("dashboard/graficos/")