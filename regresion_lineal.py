import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

temperatura = np.array([15, 16, 18, 20, 21, 23, 25, 27, 30, 32])
ventas = np.array([500, 520, 560, 580, 600, 640, 680, 700, 760, 800])

X_train, X_test, y_train, y_test = train_test_split(
    temperatura.reshape(-1, 1),
    ventas,
    test_size=0.2,
    random_state=42
)

modelo = LinearRegression()
modelo.fit(X_train, y_train)

predicciones = modelo.predict(temperatura.reshape(-1, 1))

plt.figure(figsize=(8, 5))

plt.scatter(temperatura, ventas, label="Datos reales")
plt.plot(temperatura, predicciones, label="Línea de regresión")

plt.title("Regresión Lineal Simple")
plt.xlabel("Temperatura (°C)")
plt.ylabel("Ventas")

plt.legend()
plt.grid(True)

plt.show()

r_sq = modelo.score(X_test, y_test)

print("Coeficiente:", r_sq)
