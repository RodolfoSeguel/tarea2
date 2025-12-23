#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <omp.h>
#include <time.h>

__global__ void matmul_gpu_basic(float *A, float *B, float *C, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && j < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; k++) {
            sum += A[i * n + k] * B[k * n + j];
        }
        C[i * n + j] = sum;
    }
}

__global__ void matmul_gpu_shared(float *A, float *B, float *C, int n) {
    __shared__ float sA[16][16];
    __shared__ float sB[16][16];
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = by * 16 + ty;
    int col = bx * 16 + tx;
    float sum = 0.0f;
    for (int m = 0; m < (n + 15) / 16; m++) {
        if (row < n && m * 16 + tx < n) {
            sA[ty][tx] = A[row * n + m * 16 + tx];
        } else {
            sA[ty][tx] = 0.0f;
        }
        if (col < n && m * 16 + ty < n) {
            sB[ty][tx] = B[(m * 16 + ty) * n + col];
        } else {
            sB[ty][tx] = 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < 16; k++) {
            sum += sA[ty][k] * sB[k][tx];
        }
        __syncthreads();
    }
    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}

void matmul_cpu_multicore(float *A, float *B, float *C, int n, int nt) {
    omp_set_num_threads(nt);
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++) {
                sum += A[i * n + k] * B[k * n + j];
            }
            C[i * n + j] = sum;
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) {
        printf("Uso: %s <n> <nt> <ALG>\n", argv[0]);
        printf("  n: tamaño de la matriz (nxn)\n");
        printf("  nt: número de threads CPU\n");
        printf("  ALG: 1 (CPU), 2 (GPU básico), 3 (GPU con memoria compartida)\n");
        return 1;
    }

    int n = atoi(argv[1]);
    int nt = atoi(argv[2]);
    int alg = atoi(argv[3]);

    if (n <= 0 || nt <= 0 || (alg < 1 || alg > 3)) {
        printf("Parámetros inválidos.\n");
        return 1;
    }

    printf("Ejecutando multiplicación de matrices %dx%d con ALG=%d y nt=%d\n", n, n, alg, nt);

    // Asignar matrices en host
    size_t size = n * n * sizeof(float);
    float *hA = (float *)malloc(size);
    float *hB = (float *)malloc(size);
    float *hC = (float *)malloc(size);

    // Inicializar matrices con valores aleatorios
    srand(12345);
    for (int i = 0; i < n * n; i++) {
        hA[i] = rand() / (float)RAND_MAX;
        hB[i] = rand() / (float)RAND_MAX;
        hC[i] = 0.0f;
    }

    double time_taken = 0.0;

    if (alg == 1) {
        // Versión CPU multicore
        printf("Ejecutando versión CPU multicore...\n");
        double start = omp_get_wtime();
        matmul_cpu_multicore(hA, hB, hC, n, nt);
        double end = omp_get_wtime();
        time_taken = end - start;
        printf("Tiempo de cómputo CPU: %f segundos\n", time_taken);
    } else {
        // Versiones GPU
        float *dA, *dB, *dC;
        cudaMalloc((void **)&dA, size);
        cudaMalloc((void **)&dB, size);
        cudaMalloc((void **)&dC, size);

        cudaMemcpy(dA, hA, size, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB, size, cudaMemcpyHostToDevice);
        cudaMemcpy(dC, hC, size, cudaMemcpyHostToDevice);

        dim3 block(16, 16);
        dim3 grid((n + 15) / 16, (n + 15) / 16);

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);

        if (alg == 2) {
            printf("Ejecutando versión GPU básica...\n");
            matmul_gpu_basic<<<grid, block>>>(dA, dB, dC, n);
        } else if (alg == 3) {
            printf("Ejecutando versión GPU con memoria compartida...\n");
            matmul_gpu_shared<<<grid, block>>>(dA, dB, dC, n);
        }

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        time_taken = ms / 1000.0;  // Convertir a segundos

        printf("Tiempo de cómputo GPU: %f segundos\n", time_taken);

        // Copiar resultado de vuelta (opcional, para verificación)
        cudaMemcpy(hC, dC, size, cudaMemcpyDeviceToHost);

        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    // Liberar memoria host
    free(hA);
    free(hB);
    free(hC);

    return 0;
}