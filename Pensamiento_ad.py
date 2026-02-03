# Forma de pensar de un cientifico de datos: Responde preguntas con datos.
# Pregunta → Datos → Limpieza → Análisis → Insight → Decisión → Modelo

# Ejemplo: “¿Qué clientes tienen más probabilidad de abandonar un servicio?”
# Pensamiento: ¿Qué datos tengo? ¿Qué es “abandonar”? ¿Hay datos faltantes? ¿Qué variables podrían influir?

# ¿Qué significa “operar de forma vectorizada”?
# Aplicar una operación a todos los elementos a la vez, sin bucles explícitos.

# ¿Por qué crees que esto es importante para análisis de datos?
# La vectorización permite procesar grandes volúmenes de datos de forma eficiente, lo que luego facilita analizar patrones y tendencias.

# Vectorización
# Aplicar operaciones matemáticas o lógicas sobre arrays completos de manera eficiente, sin usar bucles explícitos, aprovechando optimizaciones internas.

# import numpy as np
# ventas = np.array([2, 5, 1, 8, 4])

# ventas * 2
# Multiplica cada elemento por 2, array numérico

# ventas + 1
# Suma 1 a cada elemento, array numérico

# ventas > 4
# Genera un array booleano (True / False), [False, True, False, True, False]

# máscara booleana
# ventas[ventas > 4]
# Ahí sí obtienes los valores mayores a 4.

# ¿Para qué crees que sirve tener un array de True / False en análisis de datos?
# Un array booleano permite filtrar, seleccionar y segmentar datos según condiciones específicas, enfocando el análisis solo en la información relevante.

# A: [4, 4, 4, 4, 4]
# B: [1, 2, 4, 6, 7]

# ¿Cuál tiene mayor variabilidad?
# El segundo array
# Porque los valores se dispersan más respecto al promedio.

# ¿Por qué esto sería importante para análisis de datos?
# Porque sirve para ver la variabilidad, el array B tiene alta variabilidad

# Por qué esto es CRÍTICO para Machine Learning
# Un modelo no aprende de datos sin variabilidad
# Features constantes no aportan información
# La variabilidad permite diferenciar patrones

# ¿Por qué crees que una tabla (filas/columnas) es más útil que un array para análisis de datos reales?
# Un array representa una sola dimensión de información, mientras que una tabla permite relacionar múltiples variables, analizar interacciones entre ellas y enriquecer el contexto del análisis.

# DataFrame
# Es una tabla, cada columna es una variable, cada fila es una observación

