# Modelo más potente: Random Forest
# ¿Por qué Random Forest?: maneja relaciones no lineales, no sufre colinealidad como la regresión, funciona muy bien con lags y es estándar en Kaggle

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ruta_csv = r"C:\script_python\autoaprendizaje\docsusables\ingresos_test.csv"

df = pd.read_csv(ruta_csv)
df["fecha"] = pd.to_datetime(df["fecha"])
df = df.sort_values("fecha")

df["mes"] = df["fecha"].dt.month
df["dia_semana"] = df["fecha"].dt.dayofweek

df["ingresos_lag_1"] = df["ingresos"].shift(1)
df["ingresos_lag_7"] = df["ingresos"].shift(7)
df["media_7"] = df["ingresos"].shift(1).rolling(7).mean()

df = df.dropna()

X = df[[
    "mes", "dia_semana", "promocion",
    "ingresos_lag_1", "ingresos_lag_7", "media_7"
]]
y = df["ingresos"]


# Prueba: Random
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Entrenar Random Forest

from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Evaluar Random Forest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = mean_squared_error(y_test, y_pred_rf) ** 0.5
r2_rf = r2_score(y_test, y_pred_rf)

print(mae_rf, rmse_rf, r2_rf)

# Prueba 2: Split

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test  = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test  = y.iloc[split_index:]

rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = mean_squared_error(y_test, y_pred_rf) ** 0.5
r2_rf = r2_score(y_test, y_pred_rf)

print(mae_rf, rmse_rf, r2_rf)
# El modelo es peor que predecir siempre el promedio de ingresos.

# Random Forest: necesita muchos datos, necesita features ricas si no, sobreajusta brutalmente

# Random Forest no es mejor por defecto. Es mejor solo si el problema lo necesita.
# Un modelo más complejo que rinde peor es una señal sobre los datos, no sobre el modelador.

