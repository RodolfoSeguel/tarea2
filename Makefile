# Makefile para tarea2.cu
# Uso:  make         → compila
#       make run     → ejecuta con ejemplo
#       make clean   → borra ejecutable

# Nombre del ejecutable
TARGET = prog

# Compilador y flags
NVCC = nvcc
ARCH = sm_80
CFLAGS = -O3 -arch=$(ARCH) -Xcompiler -fopenmp
LIBS = -lgomp

# Archivos fuente
SOURCES = tarea2.cu

# Regla principal
all: $(TARGET)

$(TARGET): $(SOURCES)
	@echo "Compilando $(TARGET) con arquitectura $(ARCH) y OpenMP..."
	$(NVCC) $(CFLAGS) -o $(TARGET) $(SOURCES) $(LIBS)

# Ejecutar con ejemplo
run: $(TARGET)
	@echo "Ejecutando con matriz 2048x2048, 8 threads, ALG=3 (GPU shared)"
	./$(TARGET) 2048 8 3

# Ejemplos rápidos
run-cpu: $(TARGET)
	./$(TARGET) 1024 12 1

run-gpu: $(TARGET)
	./$(TARGET) 4096 1 2

run-best: $(TARGET)
	@echo "Versión más rápida (GPU + shared memory)"
	./$(TARGET) 4096 1 3

# Limpiar
clean:
	rm -f $(TARGET)

# Forzar recompilación
rebuild: clean all

.PHONY: all run run-cpu run-gpu run-best clean rebuild
