#!/usr/bin/env python3
"""
Общие утилиты для Лабораторной работы №8.
Функции инициализации данных для уравнения теплопроводности.
"""
import numpy as np


def u_init(x):
    """Инициальное условие: u(x, 0) = sin(3π(x - 1/6))"""
    return np.sin(3 * np.pi * (x - 1/6))


def u_left(t):
    """Левая граница: u(a, t) = -1"""
    return -1.0


def u_right(t):
    """Правая граница: u(b, t) = +1"""
    return 1.0


def resolve_dir(arg: str) -> "Path":
    """Разрешение пути к папке с данными."""
    from pathlib import Path
    p = Path(arg)
    if p.is_dir():
        return p.resolve()
    # Try relative to the lab8 directory
    p = Path(__file__).resolve().parent.parent / "ParallelComp8LAB" / "lab8" / "data" / arg
    if p.is_dir():
        return p
    raise FileNotFoundError(f"Папка с данными не найдена: {arg}")


def read_params(data_dir: "Path"):
    """Чтение параметров из in.dat: a, b, t_0, T, eps, N, M."""
    text = (data_dir / "in.dat").read_text()
    # Парсим простые значения
    params = {}
    for line in text.strip().split("\n"):
        if "=" in line:
            k, v = line.split("=", 1)
            params[k.strip()] = float(v.strip())
        else:
            parts = line.strip().split()
            if len(parts) >= 2:
                params[parts[0]] = (float(parts[0]), float(parts[1]))
    return params


# Тестовая функция
if __name__ == "__main__":
    import sys
    x = np.linspace(0, 1, 201)
    print("u_init(x) sample:", u_init(x[:5]))
    print("u_left(t) = -1, u_right(t) = +1")