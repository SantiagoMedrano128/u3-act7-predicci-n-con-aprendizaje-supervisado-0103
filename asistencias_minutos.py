# =====================================================
# EJEMPLO 2: Predicción de NÚMERO DE ASISTENCIAS a partir de MINUTOS JUGADOS
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
# Santiago Medrano Segundo NC 0103
print("Santiago Medrano Segundo NC 0103")
# 2️⃣ CREAR LOS DATOS (30 registros de temporada / bloques de minutos)
np.random.seed(7)
# Minutos jugados acumulados en la temporada (de 300 a 2,700 minutos)
minutos = np.linspace(300, 2700, 30)

# Asistencias base: ~1 asistencia cada 240 minutos jugados + ruido realista
asistencias = 0.0042 * minutos + np.random.normal(0, 1.2, 30)
asistencias = np.maximum(0, np.round(asistencias))  # Evitamos valores negativos

datos = pd.DataFrame({
    'Minutos_Jugados': np.round(minutos).astype(int),
    'Asistencias': asistencias
})

print("📊 Primeros 5 registros:")
print(datos.head())

# 3️⃣ SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Minutos_Jugados']]
y = datos['Asistencias']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ PREDECIR
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 MSE: {mse:.2f}")
print(f"📈 R²: {r2:.3f}")
print(f"📐 Fórmula: Asistencias = {modelo.intercept_:.2f} + {modelo.coef_[0]:.4f} * Minutos_Jugados")

# 7️⃣ PREDECIR ESCENARIOS FUTUROS DE MÁS MINUTOS (2,800 a 3,600 min)
minutos_futuros = pd.DataFrame({'Minutos_Jugados': np.arange(2800, 3700, 100)})
asistencias_futuras = modelo.predict(minutos_futuros)

print("\n🔮 Predicción de asistencias según mayor carga de minutos:")
for m, a in zip(minutos_futuros['Minutos_Jugados'], asistencias_futuras):
    print(f"   {m:4d} min → {a:.1f} asistencias")

# 8️⃣ VISUALIZAR
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos históricos
sns.scatterplot(x=X_train['Minutos_Jugados'], y=y_train,
                color='dodgerblue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Minutos_Jugados'], y=y_test,
                color='crimson', s=100, marker='X', label='Prueba')

# Línea de tendencia histórica
x_linea = pd.DataFrame({'Minutos_Jugados': np.linspace(300, 2700, 100)})
y_linea = modelo.predict(x_linea)
plt.plot(x_linea['Minutos_Jugados'], y_linea, color='green', linewidth=2, label='Modelo (histórico)')

# Predicción futura (zona punteada)
plt.plot(minutos_futuros['Minutos_Jugados'], asistencias_futuras, color='purple',
         linewidth=2, linestyle='--', marker='o', label='Proyección (+ minutos)')

plt.title('Predicción de Asistencias a partir de Minutos Jugados', fontsize=14, fontweight='bold')
plt.xlabel('Minutos Jugados en la Temporada')
plt.ylabel('Número de Asistencias')
plt.legend()
plt.tight_layout()
plt.show()
print("Santiago Medrano Segundo NC 0103")