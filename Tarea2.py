import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

'''
Una corredora de propiedades en Santiago quiere predecir el precio (en UF) de departamentos.
Tienen los siguientes datos:
datos = {'Superficie_m2': [50, 70, 65, 90, 45], 'Num_Habitaciones': [1, 2, 2, 3, 1],
'Distancia_Metro_km': [0.5, 1.2, 0.8, 0.2, 2.0], 'Precio_UF': [2500, 3800, 3500, 5200, 2100]}
Construye un modelo de regresión lineal múltiple para predecir el 'Precio_UF' y evalúa su rendimiento.
'''

# 1. Datos y DataFrame
datos = {'Superficie_m2': [50, 70, 65, 90, 45],
         'Num_Habitaciones': [1, 2, 2, 3, 1],
         'Distancia_Metro_km': [0.5, 1.2, 0.8, 0.2, 2.0],
         'Precio_UF': [2500, 3800, 3500, 5200, 2100]}
df = pd.DataFrame(datos)

# 2. Definir X (múltiple) e y
X = df[['Superficie_m2', 'Num_Habitaciones', 'Distancia_Metro_km']]
y = df['Precio_UF']

# 3. Dividir datos y entrenar
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Predecir y evaluar
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"Resultados de la Evaluación:")
print(f"RMSE: {rmse:.2f} (Error promedio de {rmse:.0f} de precios en UF)")
print(f"R-Cuadrado (R^2): {r2:.2f} (El modelo explica el {r2:.0%} de la variación de los precios en  UF)")


print("\nEstos resultados son sospechosamente buenos, por lo que probaremos entrenando todos los datos\n")


# Modelo
model = LinearRegression()
model.fit(X, y)

# Predicciones y evaluación
y_pred = model.predict(X)
rmse = np.sqrt(((y - y_pred) ** 2).mean())
r2 = model.score(X, y)

print("Resultados de la Evaluación con todos los datos")
print(f"RMSE: {rmse:.2f} UF")
print(f"R²: {r2:.2f}")
print("\nCuanto suben o bajan los precios según los coeficientes (en UF)")
for var, coef in zip(X.columns, model.coef_):
    print(f"{var}: {coef:.2f}")
print(f"Intercepto: {model.intercept_:.2f}")

print("\nComo vemos, los resultados de ambos modelos son muy parecidos, obteniendo un R^2 de 1.00 perfecto en ambos casos,")
print("lo que explica todas las variaciones de precios del conjunto, pero esto prácticamente imposible en una predicción real.")
print("Esto se puede deber a que el dataset es muy pequeño, y que se está evaluando con los mismos datos con los que se entrenó,")
print("por lo que estos resultados no reflejan correctamente la capacidad del modelo para predecir precios de departamentos.")