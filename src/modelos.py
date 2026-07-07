import matplotlib.pyplot as plt
import seaborn as sns


import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================
# CARGAR DATASET
# ============================================

df = pd.read_csv("data/processed/dataset_limpio.csv")

print("="*50)
print("MACHINE LEARNING")
print("="*50)

# ============================================
# CODIFICAR VARIABLES CATEGÓRICAS
# ============================================

encoder = LabelEncoder()

columnas_categoricas = [
    "Actividad",
    "Consumo_Azucar",
    "Antecedentes",
    "Riesgo_Metabolico",
    "Estilo_Vida",
    "Categoria_IMC",
    "Grupo_Edad"
]

for columna in columnas_categoricas:
    df[columna] = encoder.fit_transform(df[columna])

# ============================================
# VARIABLES
# ============================================

X = df.drop("Diabetes", axis=1)

y = df["Diabetes"]

# ============================================
# ESCALAMIENTO
# ============================================

scaler = StandardScaler()

X = scaler.fit_transform(X)

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=454
)

print(f"Entrenamiento: {len(X_train)}")

print(f"Prueba: {len(X_test)}")

# ============================================
# MODELO 1 - RANDOM FOREST
# ============================================

modelo_rf = RandomForestClassifier(
    n_estimators=100,
    random_state=454
)

modelo_rf.fit(X_train, y_train)

pred_rf = modelo_rf.predict(X_test)

plt.figure(figsize=(5,4))
sns.heatmap(
    confusion_matrix(y_test, pred_rf),
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Random Forest")
plt.xlabel("Predicción")
plt.ylabel("Real")

plt.tight_layout()

plt.savefig("dashboard/graficos/confusion_rf.png")

plt.close()

# ============================================
# MODELO 2 - REGRESIÓN LOGÍSTICA
# ============================================

modelo_lr = LogisticRegression(random_state=454)

modelo_lr.fit(X_train, y_train)

pred_lr = modelo_lr.predict(X_test)

plt.figure(figsize=(5,4))
sns.heatmap(
    confusion_matrix(y_test, pred_lr),
    annot=True,
    fmt="d",
    cmap="Greens"
)

plt.title("Regresión Logística")
plt.xlabel("Predicción")
plt.ylabel("Real")

plt.tight_layout()

plt.savefig("dashboard/graficos/confusion_lr.png")

plt.close()
# ============================================
# EVALUACIÓN RANDOM FOREST
# ============================================

acc_rf = accuracy_score(y_test, pred_rf)
pre_rf = precision_score(y_test, pred_rf)
rec_rf = recall_score(y_test, pred_rf)
f1_rf = f1_score(y_test, pred_rf)

print("\n" + "="*50)
print("RANDOM FOREST")
print("="*50)

print(f"Accuracy : {acc_rf:.4f}")
print(f"Precision: {pre_rf:.4f}")
print(f"Recall   : {rec_rf:.4f}")
print(f"F1 Score : {f1_rf:.4f}")

print("\nMatriz de Confusión")

print(confusion_matrix(y_test, pred_rf))

# ============================================
# EVALUACIÓN REGRESIÓN LOGÍSTICA
# ============================================

acc_lr = accuracy_score(y_test, pred_lr)
pre_lr = precision_score(y_test, pred_lr)
rec_lr = recall_score(y_test, pred_lr)
f1_lr = f1_score(y_test, pred_lr)

print("\n" + "="*50)
print("REGRESIÓN LOGÍSTICA")
print("="*50)

print(f"Accuracy : {acc_lr:.4f}")
print(f"Precision: {pre_lr:.4f}")
print(f"Recall   : {rec_lr:.4f}")
print(f"F1 Score : {f1_lr:.4f}")

print("\nMatriz de Confusión")

print(confusion_matrix(y_test, pred_lr))

# ============================================
# COMPARACIÓN DE MODELOS
# ============================================

comparacion = pd.DataFrame({
    "Métrica": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Random Forest": [
        acc_rf,
        pre_rf,
        rec_rf,
        f1_rf
    ],
    "Regresión Logística": [
        acc_lr,
        pre_lr,
        rec_lr,
        f1_lr
    ]
})

print("\n" + "="*50)
print("COMPARACIÓN DE MODELOS")
print("="*50)

print(comparacion)

# ============================================
# GUARDAR MÉTRICAS
# ============================================

comparacion.to_csv(
    "data/processed/metricas_modelos.csv",
    index=False
)

print("\nMétricas guardadas correctamente.")