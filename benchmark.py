import time
import numpy as np
import cuda_matmul  # ¡Tu propio módulo escrito en C++/CUDA!

def multiplicar_python_puro(A, B):
    N = len(A)
    C = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            suma = 0.0
            for k in range(N):
                suma += A[i][k] * B[k][j]
            C[i][j] = suma
    return C

# Probamos con matrices de 300 x 300 (para que Python puro no tarde demasiado)
N = 300
A_np = np.random.rand(N, N).astype(np.float32)
B_np = np.random.rand(N, N).astype(np.float32)
A_list = A_np.tolist()
B_list = B_np.tolist()

# 1. Medir Python Puro
inicio = time.time()
res_python = multiplicar_python_puro(A_list, B_list)
tiempo_python = (time.time() - inicio) * 1000

# 2. Calentamiento (Warm-up) de la GPU
_ = cuda_matmul.multiplicar_cuda(A_np, B_np)

# 3. Medir Tu Kernel CUDA
inicio = time.time()
res_cuda = cuda_matmul.multiplicar_cuda(A_np, B_np)
tiempo_cuda = (time.time() - inicio) * 1000

# 4. Validar que el resultado sea matemáticamente correcto
es_correcto = np.allclose(res_python, res_cuda, atol=1e-3)

print(f"Matriz de {N}x{N}:")
print(f"Python Puro: {tiempo_python:.2f} ms")
print(f"Tu CUDA C++: {tiempo_cuda:.2f} ms")
print(f"Aceleracion (Speedup): {tiempo_python / tiempo_cuda:.1f}x mas rapido")
print(f"¿Resultados identicos?: {es_correcto}")
