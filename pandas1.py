import pandas as pd
import matplotlib.pyplot as plt

#DataFrame 

data = {
    "fecha": ["2024-01-01", "2024-01-01", "2024-01-02"],
    "producto": ["A", "B", "A"],
    "precio": [10, 5, 10],
    "cantidad": [2, 4, 1]
}

df = pd.DataFrame(data)

# Fila
# Una fila representa una observación (un evento o registro) en un momento específico.

# Columna
# Una columna representa una variable.

# Nueva columna 

df["ingreso"] = df["precio"] * df["cantidad"]

# Agrupacion: agrupas por producto y sumas ingresos
ingresos_por_producto = df.groupby("producto")["ingreso"].sum()

#print(ingresos_por_producto)

# No se debe ir directo a Machine Learning porque primero es necesario entender, limpiar y transformar los datos, de modo que el modelo reciba información correcta, relevante y representativa.

# Evolución de ingresos en el tiempo (línea)
df.groupby("fecha")["ingreso"].sum().plot(kind="line")

# Ingresos por producto (barras)
df.groupby("producto")["ingreso"].sum().plot(kind="bar")

# Distribución de ingresos (histograma)
df["ingreso"].plot(kind="hist", bins=10)

# Imagina este escenario:
# El gráfico de línea muestra picos fuertes ciertos días
# El histograma tiene cola larga hacia la derecha

# Los ingresos no son uniformes; existen días atípicos con ingresos muy altos que generan picos, lo que sugiere eventos puntuales más que un crecimiento constante.

# Outliers = valores que se alejan mucho del patrón general.
# Ejemplos: días de promoción, errores de carga, eventos excepcionales

# Antes de entrenar un modelo, debes decidir qué representa la “normalidad” en tus datos.

#La mediana es más robusta frente a outliers porque no se ve afectada por valores extremos, mientras que la media puede distorsionarse y dejar de representar el comportamiento típico de los datos.

# Machine Learning es aprender patrones a partir de datos para hacer predicciones o decisiones, sin programar reglas explícitas.

# Regresión Lineal
# Se comienza con modelos simples para entender el comportamiento de los datos y del modelo, establecer una línea base y luego escalar a modelos más complejos cuando sea necesario.

# ¿Por qué no usamos todo el dataset para entrenar?
# Para poder evaluar si el modelo generaliza a datos que nunca ha visto.
# Se reserva parte del dataset para prueba con el fin de evaluar el desempeño real del modelo sobre datos no vistos y evitar sobreajuste.


