<div align="center">

# Simulación y Análisis de un Sistema de Control FOPDT

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)

</div>

Este repositorio contiene un conjunto de scripts en Python para modelar y analizar un proceso **FOPDT** (First Order Plus Dead Time — primer orden con retardo puro), tanto en lazo abierto como en lazo cerrado con un controlador **PI**. El objetivo es estudiar cómo cada parámetro del sistema (`K`, `τ`, `L`) y del controlador (`Kp`, `Ki`) afecta la respuesta del proceso ante un cambio de referencia (escalón).

## Modelo del sistema

El proceso se representa con la función de transferencia:

```
G(s) = K · e^(-L·s) / (τ·s + 1)
```

donde:

| Parámetro | Significado |
|---|---|
| `K` | Ganancia estática del proceso |
| `τ` | Constante de tiempo (velocidad de respuesta) |
| `L` | Retardo puro (tiempo muerto) |

El retardo `e^(-L·s)` no es una función racional, por lo que en las simulaciones se aproxima mediante la **aproximación de Padé** (orden 3), que permite representarlo como un cociente de polinomios manejable por `scipy.signal`.

## Contenido de cada script

### `Simulación_Lazo_Cerrado.py`

Simula el sistema **en lazo cerrado**, con un controlador PI en configuración paralela:

```
C(s) = Kp + Ki/s
```

Se prueban **8 escenarios** con distintas combinaciones de `Kp` y `Ki` (desde "muy lento" hasta "agresivo"), y para cada uno se calculan métricas de desempeño estándar en control de procesos:

- **EEE** (error en estado estacionario)
- **Sobrelímite / overshoot (%)**
- **Tiempo de establecimiento** (dentro de una tolerancia del 2%)
- **IAE** (integral del error absoluto)
- **ISE** (integral del error al cuadrado)

Genera un gráfico con dos paneles (respuesta del sistema y error de seguimiento), una tabla resumen en consola y un archivo `resultados_simulacion.csv` con todas las métricas, listo para abrir en Excel.

### `Variacion_K1.py` y `Variacion_K2.py`

Analizan el sistema **en lazo abierto**, variando la ganancia `K` entre 0.4 y 1.6 (manteniendo `τ` y `L` fijos), para verificar cómo `K` determina el **valor final** de la salida ante un escalón de amplitud 2. Confirman numéricamente que `K = 1.0` es el valor que produce una salida final exactamente igual a 2.0.

> Nota: ambos archivos contienen el mismo análisis; puede tratarse de una versión duplicada o de una iteración de prueba sobre el mismo escenario.

### `Variación_L.py`

Analiza el efecto del **retardo puro `L`** sobre la respuesta del sistema, probando valores de 0 a 2 minutos (con `K = 1.0` y `τ = 1.0` fijos). Calcula tiempo de subida (10%-90%) y tiempo de establecimiento para cada caso, y genera un gráfico hasta que todas las curvas alcanzan estado estacionario. La conclusión del análisis es que `L` **desplaza** la respuesta en el tiempo, pero no cambia su forma ni el valor final.

### `Variación_T.py`

Analiza el efecto de la **constante de tiempo `τ`**, variándola entre 0.2 y 8 minutos (con `K = 1.0` fijo). Genera un gráfico general de la respuesta completa y un segundo gráfico en "zoom" sobre los primeros 5 minutos, además de una tabla comparativa de tiempos de subida y establecimiento. La conclusión es que `τ` controla la **velocidad** de la respuesta (valores bajos = respuesta más rápida) sin afectar el valor final.

## Resultados generados

Los scripts guardan automáticamente sus salidas en la carpeta `graficos_sistema_minutos/`:

```
graficos_sistema_minutos/
├── 02_variando_K_objetivo2.png
├── validacion_K1_objetivo2.png
├── 03_variando_tau_K1.png
├── 03_variando_tau_K1_zoom.png
├── variacion_L_K1_tau1_estacionario.png
└── tabla_variacion_L_K1_tau1.txt
```

El script de lazo cerrado guarda además `resultados_simulacion.csv` en la raíz del proyecto.

## Cómo ejecutar

1. Instalar las dependencias:
   ```bash
   pip install numpy matplotlib scipy pandas
   ```
2. Ejecutar cualquiera de los scripts de forma independiente:
   ```bash
   python Simulación_Lazo_Cerrado.py
   python Variacion_K1.py
   python Variación_L.py
   python Variación_T.py
   ```

Cada script es autocontenido y no depende de los demás.

## Conclusiones generales del análisis

- **K** determina el valor final de la salida (ganancia estática del proceso).
- **τ** determina qué tan rápido se alcanza ese valor final.
- **L** solo retrasa la respuesta en el tiempo, sin alterar su forma.
- En lazo cerrado, el ajuste de **Kp** y **Ki** define el compromiso entre velocidad de respuesta, overshoot y estabilidad del sistema.
