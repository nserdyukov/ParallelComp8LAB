#!/usr/bin/env python3
"""
Скрипт автоматического прогона тестов и бенчмарков для ЛР №8.
Измеряет время выполнения для всех трёх версий (последовательная, Scatterv, Sendrecv)
при различных числах процессов (1, 2, 4, 8, 16), формирует CSV и графики.
"""
import os
import sys
import subprocess
import csv
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_time(output: str) -> float | None:
    """Извлекает время выполнения из вывода программы."""
    match = re.search(r"Elapsed time.*?: ([\d.]+) sec", output)
    if match:
        return float(match.group(1))
    return None


def run_cmd(cmd: list[str], timeout: int = 600) -> str:
    """Запускает команду и возвращает stdout."""
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        print(f"Ошибка при выполнении: {' '.join(cmd)}")
        if res.stderr:
            print("STDERR:", res.stderr[:500])
    return res.stdout


def main():
    # Параметры задачи (как в методичке, но уменьшены для разумного времени замеров)
    N = 800
    M = 10_000  # уменьшено для разумного времени замеров
    procs = [1, 2, 4, 8, 16]

    here = Path(__file__).resolve().parent
    report_dir = here / "report"
    plots_dir = report_dir / "plots"
    report_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    csv_path = report_dir / "compare.csv"
    results_md_path = report_dir / "results.md"

    # Версии для тестирования: (имя, команда, использует_mpi)
    versions = [
        ("sequential", ["python3", "seq_scheme.py", str(N), str(M)], False),
        ("scatterv", ["mpiexec", "--oversubscribe", "-n", "{p}", "python3", "par_scheme_scatterv.py", str(N), str(M)], True),
        ("sendrecv", ["mpiexec", "--oversubscribe", "-n", "{p}", "python3", "par_scheme_sendrecv.py", str(N), str(M)], True),
    ]

    results = []  # список словарей: {version, procs, t_par}

    for version_name, cmd_template, is_mpi in versions:
        print(f"\n=== Тестирование версии: {version_name} ===")

        for p in procs:
            if not is_mpi:
                # Последовательная версия запускается один раз (p=1)
                if p != 1:
                    continue
                cmd = cmd_template
            else:
                cmd = [c.format(p=p) if "{p}" in c else c for c in cmd_template]

            print(f"--- {version_name}, p={p} ---")
            output = run_cmd(cmd, timeout=600)
            print(output.strip()[:300])

            t_par = parse_time(output)
            if t_par is not None:
                results.append({
                    "version": version_name,
                    "procs": p,
                    "t_par": t_par,
                })
                print(f"  Время: {t_par:.4f} сек.")
            else:
                print(f"  Не удалось извлечь время для {version_name}, p={p}")

    # Сохраняем CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["version", "procs", "t_par", "speedup", "efficiency"])

        # Базовое время для ускорения — последовательная версия (p=1)
        t_seq = next((r["t_par"] for r in results if r["version"] == "sequential" and r["procs"] == 1), None)

        for r in results:
            p = r["procs"]
            t_p = r["t_par"]
            sp = t_seq / t_p if t_seq else 0
            eff = sp / p if p > 0 else 0
            writer.writerow([r["version"], p, f"{t_p:.4f}", f"{sp:.2f}", f"{eff:.2f}"])

    print(f"\nРезультаты сохранены в {csv_path}")

    # Построение графиков
    # 1. Время выполнения vs число процессов для каждой версии
    plt.figure(figsize=(10, 6))
    for version_name in ["sequential", "scatterv", "sendrecv"]:
        subset = [r for r in results if r["version"] == version_name]
        if not subset:
            continue
        ps = [r["procs"] for r in subset]
        ts = [r["t_par"] for r in subset]
        plt.plot(ps, ts, "-o", label=version_name, markersize=6)

    plt.xlabel("Число процессов (p)")
    plt.ylabel("Время выполнения (сек.)")
    plt.title(f"Время выполнения явной схемы (N={N}, M={M})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(plots_dir / "time_vs_procs.png", dpi=150)
    plt.close()

    # 2. Ускорение vs число процессов для параллельных версий
    plt.figure(figsize=(10, 6))
    for version_name in ["scatterv", "sendrecv"]:
        subset = [r for r in results if r["version"] == version_name]
        if not subset:
            continue
        ps = [r["procs"] for r in subset]
        sp = [t_seq / r["t_par"] for r in subset]
        plt.plot(ps, sp, "-o", label=version_name, markersize=6)

    # Идеальное ускорение
    plt.plot([1, max(procs)], [1, max(procs)], "k--", label="идеал y = p", alpha=0.5)
    plt.xlabel("Число процессов (p)")
    plt.ylabel("Ускорение")
    plt.title(f"Ускорение параллельных версий (N={N}, M={M})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(plots_dir / "speedup_vs_procs.png", dpi=150)
    plt.close()

    # 3. Эффективность vs число процессов
    plt.figure(figsize=(10, 6))
    for version_name in ["scatterv", "sendrecv"]:
        subset = [r for r in results if r["version"] == version_name]
        if not subset:
            continue
        ps = [r["procs"] for r in subset]
        eff = [(t_seq / r["t_par"]) / r["procs"] for r in subset]
        plt.plot(ps, eff, "-o", label=version_name, markersize=6)

    plt.axhline(y=1.0, color="k", ls="--", alpha=0.5, label="эффективность 1.0")
    plt.xlabel("Число процессов (p)")
    plt.ylabel("Эффективность")
    plt.title(f"Эффективность параллельных версий (N={N}, M={M})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(plots_dir / "efficiency_vs_procs.png", dpi=150)
    plt.close()

    # 4. Сравнение всех трёх версий на одном графике (время)
    plt.figure(figsize=(10, 6))
    for version_name in ["sequential", "scatterv", "sendrecv"]:
        subset = [r for r in results if r["version"] == version_name]
        if not subset:
            continue
        ps = [r["procs"] for r in subset]
        ts = [r["t_par"] for r in subset]
        plt.plot(ps, ts, "-o", label=version_name, markersize=6)

    plt.xlabel("Число процессов (p)")
    plt.ylabel("Время выполнения (сек.)")
    plt.title(f"Сравнение версий: время выполнения (N={N}, M={M})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(plots_dir / "compare_all.png", dpi=150)
    plt.close()

    # Markdown отчет
    md_lines = [
        f"# ЛР8: Результаты замеров производительности\n",
        f"Параметры: N={N} (точек по пространству), M={M} (точек по времени)\n",
        f"\n| Версия | p | Время (сек.) | Ускорение | Эффективность |\n",
        f"|--------|---|--------------|-----------|---------------|\n",
    ]

    for r in results:
        p = r["procs"]
        t_p = r["t_par"]
        sp = t_seq / t_p if t_seq else 0
        eff = sp / p if p > 0 else 0
        md_lines.append(f"| {r['version']} | {p} | {t_p:.4f} | {sp:.2f} | {eff:.2f} |\n")

    md_lines.append("\n## Графики\n")
    md_lines.append("- `plots/time_vs_procs.png` — время выполнения от числа процессов\n")
    md_lines.append("- `plots/speedup_vs_procs.png` — ускорение от числа процессов\n")
    md_lines.append("- `plots/efficiency_vs_procs.png` — эффективность от числа процессов\n")
    md_lines.append("- `plots/compare_all.png` — сравнение всех трёх версий\n")

    results_md_path.write_text("".join(md_lines), encoding="utf-8")
    print(f"Отчет сохранен в {results_md_path}")
    print(f"Графики сохранены в {plots_dir}/")


if __name__ == "__main__":
    main()
