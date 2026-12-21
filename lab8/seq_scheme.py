#!/usr/bin/env python3
"""
Последовательная версия явной схемы для уравнения теплопроводности.
Реализует пример 8.1 из методички ЛР8.
"""
import numpy as np
import time


def u_init(x):
    return np.sin(3 * np.pi * (x - 1/6))


def u_left(t):
    return -1.0


def u_right(t):
    return 1.0


def main():
    # Параметры из лекции (по умолчанию)
    a, b = 0.0, 1.0
    t_0, T = 0.0, 6.0
    eps = 10**(-1.5)
    N, M = 200, 20_000

    # Можно передать через аргументы или использовать значения по умолчанию
    import sys
    if len(sys.argv) > 1:
        N = int(sys.argv[1]) if sys.argv[1].isdigit() else N
    if len(sys.argv) > 2:
        M = int(sys.argv[2]) if sys.argv[2].isdigit() else M
    if len(sys.argv) > 3:
        eps = float(sys.argv[3]) if sys.argv[3].replace('.','',1).isdigit() else eps

    x, h = np.linspace(a, b, N+1, retstep=True)
    t, tau = np.linspace(t_0, T, M+1, retstep=True)

    u = np.empty((M+1, N+1))

    # Инициализация
    for n in range(N+1):
        u[0, n] = u_init(x[n])

    # Граничные условия
    for m in range(M+1):
        u[m, 0] = u_left(t[m])
        u[m, -1] = u_right(t[m])

    # Основной цикл явной схемы
    start_time = time.time()
    for m in range(M):
        for n in range(1, N):
            d2 = (u[m, n+1] - 2*u[m, n] + u[m, n-1]) / h**2
            d1 = (u[m, n+1] - u[m, n-1]) / (2*h)
            u[m+1, n] = u[m, n] + eps*tau*d2 + tau*u[m, n]*d1 + tau*u[m, n]**3

    elapsed = time.time() - start_time
    print(f"Elapsed time (sequential): {elapsed:.4f} sec.")

    # Вывод первых строк для проверки
    print(f"u[0, :] (initial): {u[0, :5]}")
    print(f"u[1, :] (after first step): {u[1, :5]}")


if __name__ == "__main__":
    main()
