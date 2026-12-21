#!/usr/bin/env python3
"""
Быстрый тест Sendrecv версии с уменьшенным M.
"""
import numpy as np
import time
from mpi4py import MPI


def u_init(x):
    return np.sin(3 * np.pi * (x - 1/6))


def u_left(t):
    return -1.0


def u_right(t):
    return 1.0


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    a, b = 0.0, 1.0
    t_0, T = 0.0, 6.0
    eps = 10**(-1.5)
    N, M = 800, 1000  # Маленький M для быстрого теста

    x, h = np.linspace(a, b, N+1, retstep=True)
    t, tau = np.linspace(t_0, T, M+1, retstep=True)

    comm_cart = comm.Create_cart(dims=[numprocs], periods=[False], reorder=True)
    rank_cart = comm_cart.Get_rank()
    left_neighbor, right_neighbor = comm_cart.Shift(0, 1)

    if rank == 0:
        ave, res = divmod(N+1, numprocs)
        rcounts = np.empty(numprocs, dtype=np.int32)
        displs = np.empty(numprocs, dtype=np.int32)
        for k in range(numprocs):
            rcounts[k] = ave + 1 if k < res else ave
            displs[k] = 0 if k == 0 else displs[k-1] + rcounts[k-1]
    else:
        rcounts = None
        displs = None

    rcounts = comm_cart.bcast(rcounts, root=0)
    displs = comm_cart.bcast(displs, root=0)

    N_part = int(rcounts[rank])
    ghost_left = 1 if rank > 0 else 0
    ghost_right = 1 if rank < numprocs - 1 else 0
    N_part_aux = N_part + ghost_left + ghost_right

    u_part_aux = np.empty((M+1, N_part_aux))

    if rank == 0:
        u0 = u_init(x)
    else:
        u0 = None

    u_part_init = np.empty(N_part)
    comm_cart.Scatterv([u0, rcounts, displs, MPI.DOUBLE], [u_part_init, N_part, MPI.DOUBLE], root=0)

    offset = ghost_left
    u_part_aux[0, offset:offset+N_part] = u_part_init

    if rank == 0:
        u_part_aux[:, 0] = u_left(t)
    if rank == numprocs - 1:
        u_part_aux[:, -1] = u_right(t)

    start_time = MPI.Wtime()

    for m in range(M):
        if left_neighbor != MPI.PROC_NULL:
            send_left = u_part_aux[m, offset]
            recv_left = np.empty(1, dtype=np.float64)
            comm_cart.Sendrecv([send_left, 1, MPI.DOUBLE], left_neighbor, 1,
                               [recv_left, 1, MPI.DOUBLE], left_neighbor, 0)
            u_part_aux[m, offset-1] = recv_left[0]

        if right_neighbor != MPI.PROC_NULL:
            send_right = u_part_aux[m, offset+N_part-1]
            recv_right = np.empty(1, dtype=np.float64)
            comm_cart.Sendrecv([send_right, 1, MPI.DOUBLE], right_neighbor, 0,
                               [recv_right, 1, MPI.DOUBLE], right_neighbor, 1)
            u_part_aux[m, offset+N_part] = recv_right[0]

        for n in range(1, N_part_aux-1):
            d2 = (u_part_aux[m, n+1] - 2*u_part_aux[m, n] + u_part_aux[m, n-1]) / h**2
            d1 = (u_part_aux[m, n+1] - u_part_aux[m, n-1]) / (2*h)
            u_part_aux[m+1, n] = u_part_aux[m, n] + eps*tau*d2 + tau*u_part_aux[m, n]*d1 + tau*u_part_aux[m, n]**3

        if rank == 0:
            u_part_aux[m+1, 0] = u_left(t[m+1])
        if rank == numprocs - 1:
            u_part_aux[m+1, -1] = u_right(t[m+1])

    elapsed = MPI.Wtime() - start_time

    u_part_final = u_part_aux[M, offset:offset+N_part].copy()
    u_full = None
    if rank == 0:
        u_full = np.empty(N+1)

    comm_cart.Gatherv([u_part_final, N_part, MPI.DOUBLE],
                      [u_full, rcounts, displs, MPI.DOUBLE], root=0)

    if rank == 0:
        print(f"Elapsed time (Sendrecv + cart, M={M}): {elapsed:.4f} sec.")
        print(f"u[0, :] (initial): {u_full[:5]}")
        print(f"u[-1, :] (final): {u_full[-5:]}")


if __name__ == "__main__":
    main()