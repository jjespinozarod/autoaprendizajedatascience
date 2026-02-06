import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ruta_csv = r"C:\script_python\autoaprendizaje\docsusables\ingresos_test.csv"

df = pd.read_csv(ruta_csv)

#print(df.info()) # Esto nos dice: número de filas, columnas, tipo de dato (int, float, object) y valores nulos

#print(df.describe()) # Esto sirve para: ver rangos, detectar valores atípicos y entender la escala de los datos

# ¿Qué cosas hacen que se venda más o menos?
# el canal (web vs tienda), si hay promoción, el momento en el tiempo (fecha), el comportamiento histórico
# Los costos: suelen ser consecuencia del volumen, o variables de negocio, no de demanda

#print(df.isnull().sum()) # Revisar valores nulos

df["fecha"] = pd.to_datetime(df["fecha"]) # Convertir fecha a formato correcto

#print(df.dtypes) # Verificamos

df["mes"] = df["fecha"].dt.month
df["dia_semana"] = df["fecha"].dt.dayofweek

#print(df.head(20))

# plt.figure()
# sns.histplot(df["ingresos"], bins=20, kde=True)
# plt.title("Distribución de ingresos")
# plt.savefig("distribucion_ingresos.png")
# plt.close()

# Si entrenamos un modelo sin EDA, el modelo puede aprender patrones incorrectos, ruido o valores atípicos, lo que genera predicciones poco confiables y mala generalización.

X = df[["mes", "dia_semana", "promocion"]]
y = df["ingresos"]

X = pd.get_dummies(X, drop_first=True)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Si evaluamos el modelo con los mismos datos de entrenamiento, el modelo solo memoriza y reproduce información conocida, dando una falsa sensación de buen desempeño.

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train) # Entrenamiento de modelo

# PREDICCIONES
y_pred = model.predict(X_test)

# Evaluación del modelo
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print(mae, rmse, r2)

# 📊 Interpretación básica de métricas

# MAE → error promedio en unidades de ingresos
# RMSE → penaliza errores grandes
# R² → qué porcentaje de la variabilidad explica el modelo

# 📌 Regla práctica

# R² ≈ 0 → modelo malo
# R² ≈ 0.6–0.8 → aceptable
# R² ≈ 0.9+ → sospecha de overfitting

# si R² = 0.25 : El modelo explica solo el 25% de la variabilidad de los ingresos. Esto indica que el modelo no está capturando bien los patrones del negocio.
# Qué se hace DESPUÉS: 1. Revisar variables (X), ¿faltan variables importantes? ¿las actuales realmente explican ingresos?
# 2. Feature Engineering (MUY IMPORTANTE), transformar variables, crear nuevas, eliminar ruido: df["ingresos_lag_1"] = df["ingresos"].shift(1)
# 3. Probar modelos más potentes, Decision Tree, Random Forest, Gradient Boosting
# 4. Validar con datos nuevos, cross-validation, nuevos períodos de tiempo.

# Un mal R² no se arregla con magia, se arregla entendiendo mejor el problema y los datos.

# Variables de retraso (lags)

df = df.sort_values("fecha")

df["ingresos_lag_1"] = df["ingresos"].shift(1)
df["ingresos_lag_7"] = df["ingresos"].shift(7)

# Medias móviles

df["media_7"] = df["ingresos"].rolling(7).mean()

# Eliminar filas inválidas

df = df.dropna() # Esto es obligatorio después de usar shift y rolling.

# Redefinir X e y

X = df[
    ["mes", "dia_semana", "promocion",
     "ingresos_lag_1", "ingresos_lag_7", "media_7"]
]

y = df["ingresos"]

# Reentrenar modelo base

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Re-evaluar

r2_score(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print(mae, rmse, r2)

# El modelo empeoró al agregar lags y medias móviles.
# Y eso NO es un error. Es información valiosa.

# Estás usando train_test_split aleatorio con datos temporales ⚠️

# Cuando usas lags: mezclas pasado y futuro, el modelo ve información inconsistente y se rompe la estructura temporal
# Series temporales NO se separan aleatoriamente.

# El modelo base ya explicaba bien el patrón

# Un R² de 0.84 indica que:
# mes, dia_semana, promocion ya explicaban casi todo.
# Agregar lags: introdujo ruido, aumentó colinealidad o confundió al modelo lineal

# Separación temporal 80 / 20

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test  = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test  = y.iloc[split_index:]

# Reentrenar regresión lineal

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print(mae, rmse, r2)

# Por qué este tipo de split representa mejor la realidad del negocio que uno aleatorio?
# Porque respeta el orden cronológico de los datos y evita que el modelo aprenda información del futuro al entrenar.
# En series temporales no se mezclan pasado y futuro.

