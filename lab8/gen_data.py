#!/usr/bin/env python3
"""
Генератор тестовых данных для Лабораторной работы №8.
Создает папку с данными и файл in.dat с параметрами задачи.
"""
import sys
import argparse
import numpy as np
from pathlib import Path
import common


def main():
    parser = argparse.ArgumentParser(description="Генератор тестовых данных для ЛР8")
    parser.add_argument("N", type=int, default=200, nargs="?", help="Число точек по пространству (по умолчанию 200)")
    parser.add_argument("M", type=int, default=20000, nargs="?", help="Число точек по времени (по умолчанию 20000)")
    parser.add_argument("--eps", type=float, default=10**(-1.5), help="Параметр ε (по умолчанию 10^-1.5)")
    args = parser.parse_args()

    N = args.N
    M = args.M
    eps = args.eps

    name = f"N{N}_M{M}_eps{eps}"
    out_dir = Path(__file__).resolve().parent / "data" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    a, b = 0.0, 1.0
    t_0, T = 0.0, 6.0

    x, h = np.linspace(a, b, N+1, retstep=True)
    t, tau = np.linspace(t_0, T, M+1, retstep=True)

    u0 = u_init(x)

    # Сохраняем параметры в in.dat
    with open(out_dir / "in.dat", "w") as f:
        f.write(f"a = {a}\n")
        f.write(f"b = {b}\n")
        f.write(f"t_0 = {t_0}\n")
        f.write(f"T = {T}\n")
        f.write(f"eps = {eps}\n")
        f.write(f"N = {N}\n")
        f.write(f"M = {M}\n")

    # Сохраняем начальные данные
    np.save(out_dir / "u_init.npy", u0)
    np.save(out_dir / "x.npy", x)
    np.save(out_dir / "t.npy", t)
    np.save(out_dir / "h.npy", np.array([h]))
    np.save(out_dir / "tau.npy", np.array([tau]))

    print(f"Сгенерированы данные для ЛР8 N={N}, M={M}, ε={eps} в {out_dir}")


if __name__ == "__main__":
    main()
