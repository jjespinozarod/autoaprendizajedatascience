import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import seaborn as sns

# Se transformó un dataset transaccional en una serie temporal agregada, permitiendo la extracción de patrones temporales útiles para modelos de ML no lineales.

ruta_csv = r"C:\script_python\autoaprendizaje\docsusables\doc_060226.csv"

df = pd.read_csv(ruta_csv)

# Convertir a datetime aplicando formato (este caso latino)
df["Order Date"] = pd.to_datetime(df["Order Date"],format="%d/%m/%Y")
df["Ship Date"] = pd.to_datetime(df["Ship Date"],format="%d/%m/%Y")

# Crear columnas con dia, mes y año de las fechas de Order
df["Day_Order"] = df["Order Date"].dt.day
df["Month_Order"] = df["Order Date"].dt.month
df["Day_of_week_Order"] = df["Order Date"].dt.dayofweek

#print(df.head(15))

#Validar datos (day y mes mayores a 12)
# resultados = df.loc[df['Month_Order'] > 12, 'Day_Order']
# print(resultados)

# Limpiamos nulos de las columnas para tener informacion para usar
df = df.dropna(subset=["Order Date", "Sales"])

# Vamos a convertir ventas por ítem → ventas por día
df_daily = (df.groupby("Order Date", as_index=False).agg({"Sales": "sum"}))

# print(df_daily.head())
# print(df_daily.tail())
# print(df_daily.shape)

# Variables temporales sobre el agregado
df_daily["day"] = df_daily["Order Date"].dt.day
df_daily["month"] = df_daily["Order Date"].dt.month
df_daily["day_of_week"] = df_daily["Order Date"].dt.dayofweek

# Visualización (antes de ML)
import matplotlib.pyplot as plt

# plt.figure(figsize=(12,5))
# plt.plot(df_daily["Order Date"], df_daily["Sales"])
# plt.title("Ventas diarias")
# plt.xlabel("Fecha")
# plt.ylabel("Ventas")
# plt.tight_layout()
# plt.title("Ordenes de ventas")
# plt.savefig("order_sales.png")
# plt.close()

# Transformación para estabilizar la serie
df_daily["Sales_log"] = np.log1p(df_daily["Sales"])

# plt.figure(figsize=(12,5))
# plt.plot(df_daily["Order Date"], df_daily["Sales_log"])
# plt.title("Ventas diarias (log transform)")
# plt.savefig("order_sales_estable.png")
# plt.close()

# Features temporales realistas
df_daily["day_of_week"] = df_daily["Order Date"].dt.dayofweek
df_daily["month"] = df_daily["Order Date"].dt.month

df_daily["lag_1"] = df_daily["Sales_log"].shift(1)
df_daily["lag_7"] = df_daily["Sales_log"].shift(7)
df_daily["rolling_7"] = df_daily["Sales_log"].rolling(7).mean()

df_daily = df_daily.dropna()

split = int(len(df_daily) * 0.8)

train = df_daily.iloc[:split]
test  = df_daily.iloc[split:]

y_true = test["Sales_log"]
y_pred = test["lag_1"]

from sklearn.metrics import mean_absolute_error, r2_score

print(mean_absolute_error(y_true, y_pred), r2_score(y_true, y_pred))

# Si el baseline temporal falla, el ML complejo también fallará