# Tarea 2: Multiplicación de Matrices – CPU vs GPU (CUDA)

**Autor:** Rodolfo Seguel
**Fecha:** 22-12-2025

## Descripción

Implementación de la multiplicación de matrices cuadradas `n × n` en tres versiones:

1. **CPU multicore** con OpenMP.
2. **GPU básico** con memoria global.
3. **GPU optimizado** con memoria compartida.

## Requisitos

- Compilador CUDA (nvcc)
- OpenMP
- GPU NVIDIA con compute capability ≥ 7.0 (ej. RTX A4000, A5000, A6000, RTX 30xx/40xx)

## Compilación

```bash
make                    # genera el ejecutable ./prog
make clean              # elimina el ejecutable y archivos temporales
```

> Nota: El `Makefile` está configurado para arquitectura `sm_80` (Ampere).

## Ejecución

```bash
./prog <n> <nt> <ALG>
```

| Parámetro | Descripción                                    |
|-----------|------------------------------------------------|
| `n`       | Tamaño de las matrices (n×n)                   |
| `nt`      | Número de threads CPU (solo usado con ALG=1)   |
| `ALG`     | 1 → CPU, 2 → GPU básico, 3 → GPU + shared mem  |

**Ejemplos:**
```bash
./prog 4096 64 1      # CPU con todos los hilos del nodo
./prog 4096  1 2      # GPU básico
./prog 4096  1 3      # GPU optimizado (recomendado)
```

## Experimentos realizados

- **Tamaños de matriz (N):** 256, 512, 1024, 2048, 4096, 8192, 16384.
- **CPU:** máximo número de hilos disponibles en el nodo (64).

### Hardware utilizado

Para los experimentos se utilizó al hardware correspondiente al supercomputador Patagón de la Univeridad Austral de Chile:

- CPU: 64x CPU Cores AMD EPYC 9534
- GPU: 1x 16GB NVIDIA A4000 GPU

## Resultados

### Tiempo de ejecución vs Tamaño de matriz (escala log-log)

![Tiempo de ejecución](figures/tiempo_vs_n.png)

### Speedup respecto a la versión CPU (escala logarítmica en X)

![Speedup respecto a CPU](figures/speedup_vs_n.png)

## Análisis e interpretación

| Tamaño de matriz (N) |        256 |        512 |       1024 |       2048 |       4096 |       8192 |
|----------------------|------------|------------|------------|------------|------------|------------|
| `CPU`                |   0.005277 |   0.040027 |   0.424669 |   5.481948 |  59.462347 | 505.637162 |
| `GPU`                |   0.000131 |   0.000316 |   0.001921 |   0.014680 |   0.116912 |   0.952344 |
| `GPU shared`         |   0.000121 |   0.000261 |   0.001491 |   0.011165 |   0.088674 |   0.701036 |

Los resultados obtenidos evidencian una clara superioridad de las implementaciones en GPU frente a la versión multicore en CPU, con diferencias que se acrecientan notablemente a medida que aumenta el tamaño de las matrices (N). Esto es coherente con la naturaleza paralela del problema de multiplicación de matrices y la capacidad de las GPUs para resolver este tipo de problemas.

Más concretamente, tanto el algoritmo GPU básico como el optimizado con memoria compartida presentan tiempos de ejecución de varias órdenes de magnitud inferiores a la versión CPU, alcanzando speedups superiores a 500x y 700x para N = 8192.

Sin embargo, esta diferencia de rendimiento entre los dos kernels GPU es significativamente menor, debido a que el kernel con memoria compartida solo mejora entre un 5% y un 25% respecto al kernel básico. Esta ganancia, aunque es relativamente pequeña, mantiene un ligero aumento relativamente constante junto con N, lo que indica una mejor escalabilidad del algoritmo optimiazado.

El gráfico de tiempo de cómputo muestra que las tres implementaciones poseen curvas muy similares, lo que es el comportamiento esperado para el problema. No obstante, las tres difieren drásticamente en su altura debido a la eficiencia de cada algoritmo.

Por otro lado, el gráifo de speedup muestra un comportamiento logarítmico en ambas implementaciones GPU. Esto ocurre porque para valores bajos de N, los ajustes para la optimización del algoritmo ocupan un mayor porcentaje del tiempo total de cómputo, reduciendo la ganancia efectiva. Por el otro extremo de la curva, para valores altos de N, las GPU comienzan a alcanzar su techo de rendimiento, limitando cada vez más las ganancias con el aumento del tamaño del problema.

Es posible también que exista una mayor competitividad del kernel básico debido a mejoras introducidas en las arquitecturas de tarjetas más modernas como la utilizada en este trabajo. Estos avances reducirían la penalización por accesos no eficientes realizados a la memoria global, lo que explicaría que la mejora del algoritmo GPU optimizado sea solo un poco mejor que el básico.

A pesar de que la ganancia del kernel con memoria compartida es relativamente menor a lo esperado, la optimización sigue siendo significativa y totalmente justificada. El algoritmo no solo ofrece un mayor rendimiento abosulto, sino también una mayor escalabilidad. Queda demostrado entonces que aunque las mejoras correspondientes a la evolución de la arquitectura GPU han reducido la brecha entre implementaciones optimizadas y no optimizadas, las optimizaciones como la realizada en este trabajo continúan siendo relevantes.

## Estructura del proyecto

```
.
├── tarea2.cu              ← Código fuente principal
├── Makefile               ← Compilación con nvcc + OpenMP
├── figures/
│   ├── tiempo_vs_n.png
│   └── speedup_vs_n.png
└── README.md              ← Este archivo
```

