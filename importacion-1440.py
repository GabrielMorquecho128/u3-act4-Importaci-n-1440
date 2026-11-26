import pandas as pd
import matplotlib.pyplot as plt

# marco morquecho NC 1440
# 1. Crear diccionario con datos de cuentas de ahorro
cuentas_ahorro = {
    'numero_cuenta': [1111, 2222, 3333, 4444, 5555, 6666],
    'titular': ['Ana', 'Luis', 'Sofia', 'Carlos', 'Maria', 'Jorge'],
    'fecha_apertura': ['2020-01-15', '2019-05-20', '2021-08-10', '2022-03-05', '2018-11-30', '2023-02-14'],
    'saldo_actual': [45000, 120000, 15000, 80000, 200000, 5000],
    'tasa_interes_anual': [5.5, 6.0, 5.0, 6.5, 7.0, 4.5],
    'movimientos_mes': [12, 8, 15, 5, 20, 25],
    'tipo_cuenta': ['Digital', 'Tradicional', 'Digital', 'Premium', 'Premium', 'Basica'],
    'estado': ['Activa', 'Activa', 'Activa', 'Activa', 'Activa', 'Bloqueada'],
    'tarjeta_debito': [True, True, True, True, True, False],
    'banco': ['Banamex', 'BBVA', 'Santander', 'Banamex', 'BBVA', 'Santander']
}

print("Analisis Exploratorio de datos")
print("Exploratory Data Analysis por Marco Morquecho NC 1440")
print("5. Crear el diccionario con 10 listas y 6 elementos")

# 2. Convertir diccionario en DataFrame
df = pd.DataFrame(cuentas_ahorro)
print("\n--- TABLA ORIGINAL DE CUENTAS DE AHORRO ---")
print(df)

# 3. Exportar los datos a CSV
print("+-+-+- Convertir el DataFrame en archivo CSV +-+-+-")
df.to_csv(
    'cuentas_ahorro_1440.csv',
    index=False,
    encoding='utf-8-sig'
)
print("\nArchivo CSV creado correctamente")

print("-+-+-+ 8. Leer los datos desde el archivo CSV -+-+-+")
print("cuentas_ahorro_1440.csv")

# 4. Leer el archivo CSV
df = pd.read_csv('cuentas_ahorro_1440.csv')
print("\n--- DATOS LEIDOS DESDE CSV ---")
print(df)

print("+-+-+- 9. Analisis Exploratorio de Datos (EDA) +-+-+-")

# 5. Primeros y ultimos registros
print("+-+-+- \n1. PRIMEROS REGISTROS (Head): +-+-+-")
print(df.head(3))

print("+-+-+- \n2. ULTIMOS REGISTROS (Tail): +-+-+-")
print(df.tail(2))

# 6. Dimensiones y estructura
print("+-+-+- 6. Dimensiones y estructura +-+-+-")
print(df)
print("\n3. DIMENSIONES (Filas, Columnas):", df.shape)
print("\n4. NOMBRES DE COLUMNAS:\n", df.columns)
print("\n5. TIPOS DE DATOS:\n", df.dtypes)
print("\n6. INFORMACION GENERAL:")
df.info()

# 7. Estadisticas y limpieza
print("+-+-+- \n7. ESTADISTICAS DESCRIPTIVAS: +-+-+-")
print(df.describe())

print("\n8. VALORES FALTANTES (Nulls):")
print(df.isnull().sum())

print("\n9. REGISTROS DUPLICADOS:")
print(df.duplicated().sum())

print("\n10. VALORES UNICOS POR COLUMNA:")
print(df.nunique())
print("Tipos de cuenta unicos:", df['tipo_cuenta'].unique())

# 8. Analisis especifico
print("\n11. CUENTAS POR BANCO:")
print(df['banco'].value_counts())

print("\n12. SALDO PROMEDIO: $", df['saldo_actual'].mean())
print("13. SALDO MAXIMO: $", df['saldo_actual'].max())
print("14. SALDO MINIMO: $", df['saldo_actual'].min())

# 9. Ordenamiento, filtrado y agrupacion
print("9. Ordenamiento, filtrado y agrupacion")

print("+-+-+-\n15. CUENTAS ORDENADAS POR SALDO (Mayor a menor): +-+-+-")
print(df.sort_values(by='saldo_actual', ascending=False))

print("\n16. CUENTAS CON SALDO MAYOR A $50,000:")
filtro = df[df['saldo_actual'] > 50000]
print(filtro)

print("\n17. RESUMEN POR TIPO DE CUENTA:")
resumen = df.groupby('tipo_cuenta').agg(
    cuentas=('numero_cuenta', 'count'),
    saldo_promedio=('saldo_actual', 'mean'),
    saldo_maximo=('saldo_actual', 'max')
)
print(resumen)

# 18. Grafica de barras: Cuentas por banco
print("18. Grafica de barras: Cuentas por banco")
conteo = df['banco'].value_counts()
plt.figure(figsize=(8, 5))
plt.bar(conteo.index, conteo.values, color='skyblue')
plt.title('Cuentas por banco Marco Morquecho NC 1440')
plt.xlabel('Banco')
plt.ylabel('Cantidad de cuentas')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# 19. Grafica de barras: Saldos por titular
plt.figure(figsize=(8, 5))
plt.bar(df['titular'], df['saldo_actual'], color='lightgreen')
plt.title('Saldo actual por titular EDA Marco Morquecho NC 1440')
plt.xlabel('Titular')
plt.ylabel('Saldo en pesos')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# 20. Histograma: Distribucion de movimientos mensuales
plt.figure(figsize=(8, 5))
plt.hist(df['movimientos_mes'], bins=5, color='orange', edgecolor='black')
plt.title('Distribucion de movimientos mensuales EDA Marco NC 1440')
plt.xlabel('Movimientos por mes')
plt.ylabel('Frecuencia')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# 21. Grafica de dispersion: Tasa de interes vs Saldo
plt.figure(figsize=(8, 5))
plt.scatter(df['tasa_interes_anual'], df['saldo_actual'], color='red', s=100)
plt.title('Relacion entre tasa de interes y saldo EDA Marco NC 1440')
plt.xlabel('Tasa de interes anual (%)')
plt.ylabel('Saldo actual')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# 22. Matriz de correlacion
correlacion = df.corr(numeric_only=True)
print("\n--- MATRIZ DE CORRELACION ---")
print(correlacion)

plt.figure(figsize=(9, 6))
plt.imshow(correlacion, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(correlacion.columns)), correlacion.columns, rotation=45)
plt.yticks(range(len(correlacion.columns)), correlacion.columns)
plt.title('Matriz de correlacion EDA Marco NC 1440')
plt.tight_layout()
plt.show()

# 23. Conclusiones
print("\n--- CONCLUSIONES MARCO MORQUECHO NC 1440 ---")
print("1. Se analizaron seis cuentas de ahorro.")
print("2. El saldo mas alto pertenece a Maria.")
print("3. BBVA tiene dos cuentas registradas.")
print("4. Los saldos permiten comparar el comportamiento de los clientes.")
print("5. Estos datos pueden utilizarse posteriormente en Machine Learning.")
