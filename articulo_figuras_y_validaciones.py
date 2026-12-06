#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Complementos de evacuacion_VES.py para el artículo
==================================================
No modifica el script principal; lo importa. Sirve para:

  1. figuras      : regenerar las 4 figuras del artículo (flujo, red, rutas, sensibilidad).
  2. kappa        : acuerdo entre dos evaluadores a partir de los CSV que descarga la página.
  3. consenso     : aplicar los niveles de riesgo validados (CSV del evaluador "Consenso"),
                    comparar con los preliminares y recalcular TODOS los resultados.
  4. campo        : concordancia de la verificación en campo (nivel previo vs nivel observado).
  5. caminata     : comparar tiempos medidos a pie con los del modelo (velocidad).
  6. sus          : puntaje de usabilidad (System Usability Scale) de la prueba con vecinos.

Uso (desde la carpeta donde están ambos archivos .py):
    python articulo_figuras_y_validaciones.py figuras  [carpeta_salida]
    python articulo_figuras_y_validaciones.py kappa    evalA.csv evalB.csv
    python articulo_figuras_y_validaciones.py consenso consenso.csv [carpeta_salida]
    python articulo_figuras_y_validaciones.py campo    campo.csv
    python articulo_figuras_y_validaciones.py caminata caminata.csv
    python articulo_figuras_y_validaciones.py sus      sus.csv

Formato de los CSV de evaluación (el que descarga la página):
    tramo,evaluador,V1,V2,V3,E1,E2,E3,C1,C2,C3,nivel,fecha_imagen,nota
"""
import os
import sys
import importlib.util

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

AQUI = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("ves", os.path.join(AQUI, "evacuacion_VES.py"))
ves = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ves)

NIVELES = ["Bajo", "Medio", "Alto"]


# ----------------------------------------------------------------------------
# 1. FIGURAS DEL ARTÍCULO
# ----------------------------------------------------------------------------
def figuras_articulo(carpeta):
    os.makedirs(carpeta, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Serif"
    G = ves.construir_grafo()
    pos = ves.disposicion(G)
    _, r_seg, r_cor, _ = ves.tabla_resultados(G)

    # Fig. 1: flujo metodológico
    fig, ax = plt.subplots(figsize=(4.8, 6.2))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 14)
    pasos = [
        ("1. Datos del sector", "Nodos y coordenadas (Google Maps); distancias de tramos; destino = parque"),
        ("2. Clasificación del riesgo", "Factores viales (V), estructurales (E) y críticos (C) → Bajo / Medio / Alto"),
        ("3. Grafo ponderado G = (V, E, w)", "w_e = d_e + p(r_e), con p = 0 / 25 / 60 m"),
        ("4. Algoritmo de Dijkstra desde el parque", "Ruta segura (costo w) y ruta más corta (costo d) para las 26 esquinas"),
        ("5. Indicadores", "Cambio de ruta, desvío (%), tiempo a 1.2 m/s, exposición al riesgo evitada"),
        ("6. Análisis complementarios", "Sensibilidad y robustez · carga por acceso · cierre de tramos · acuerdo (κ)"),
        ("7. Herramienta de difusión", "Página web con mapa, hoja imprimible por esquina y código QR"),
    ]
    h, gap, y = 1.55, 0.35, 13.6
    for i, (t, s) in enumerate(pasos):
        y0 = y - h
        ax.add_patch(FancyBboxPatch((0.4, y0), 9.2, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc="#D6E6FA" if i in (2, 3) else "#EAF1FB", ec="#1456d6", lw=1.2))
        ax.text(5, y0 + h * 0.68, t, ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax.text(5, y0 + h * 0.28, s, ha="center", va="center", fontsize=6.4)
        if i < len(pasos) - 1:
            ax.annotate("", xy=(5, y0 - gap + 0.03), xytext=(5, y0),
                        arrowprops=dict(arrowstyle="-|>", color="#1456d6", lw=1.2))
        y = y0 - gap
    fig.savefig(os.path.join(carpeta, "fig_flujo.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

    # Fig. 2: red
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    ves._dibujar_base(G, pos, ax, etiquetas_peso=False)
    for t in ax.texts:
        t.set_fontsize(7)
    ves.leyenda_riesgo(ax); ax.axis("off")
    fig.savefig(os.path.join(carpeta, "fig_red.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

    # Fig. 3: rutas (dos paneles)
    fig, axes = plt.subplots(2, 1, figsize=(5.0, 8.6))
    for ax, rutas, tit in [(axes[0], r_cor, "(a) Ruta más corta (solo distancia)"),
                           (axes[1], r_seg, "(b) Ruta segura (distancia + riesgo)")]:
        ves._dibujar_base(G, pos, ax, etiquetas_peso=False)
        usadas = set()
        for n, r in rutas.items():
            for k in range(len(r) - 1):
                usadas.add(tuple(sorted((r[k], r[k + 1]))))
        for (i, j) in usadas:
            ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]], color="black", lw=4, alpha=.5, zorder=0)
        if ax is axes[1]:
            cam = [n for n in r_seg if n != 0 and r_seg[n] != r_cor[n]]
            nx.draw_networkx_nodes(G, pos, nodelist=cam, node_color="#FFD1D1", edgecolors="#C0392B",
                                   linewidths=2.2, node_size=520, ax=ax)
            nx.draw_networkx_labels(G, pos, labels={n: str(n) for n in cam}, font_size=7, ax=ax)
        ax.set_title(tit, fontsize=9); ax.axis("off")
    ves.leyenda_riesgo(axes[1], extra=[
        plt.Line2D([0], [0], color="black", lw=4, alpha=.5, label="Tramos usados"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFD1D1", markeredgecolor="#C0392B",
                   markeredgewidth=2, markersize=9, label="Ruta cambia")])
    for ax in axes:
        for t in ax.texts:
            t.set_fontsize(7)
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "fig_rutas.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

    # Fig. 4: sensibilidad
    s = ves.sensibilidad_aditiva(r_seg, r_cor)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
    for ax, col, tit in [(axes[0], "rutas_distintas_vs_base", "(a) Respecto del modelo base (25/60)"),
                         (axes[1], "rutas_distintas_vs_distancia_pura", "(b) Respecto de la distancia pura")]:
        pv = s.pivot(index="p_medio", columns="p_alto", values=col).sort_index(ascending=False)
        im = ax.imshow(pv.values, cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(pv.columns))); ax.set_xticklabels(pv.columns, fontsize=6)
        ax.set_yticks(range(len(pv.index))); ax.set_yticklabels(pv.index, fontsize=6)
        mx = np.nanmax(pv.values)
        for a in range(pv.shape[0]):
            for b in range(pv.shape[1]):
                v = pv.values[a, b]
                if not np.isnan(v):
                    ax.text(b, a, int(v), ha="center", va="center", fontsize=5.5,
                            color="white" if v > mx / 2 else "black")
        ax.set_xlabel("Penalización riesgo alto (m)", fontsize=7)
        ax.set_ylabel("Penalización riesgo medio (m)", fontsize=7); ax.set_title(tit, fontsize=8)
        cb = fig.colorbar(im, ax=ax, shrink=.8); cb.ax.tick_params(labelsize=6)
        cb.set_label("Nodos con ruta distinta (de 26)", fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "fig_sens.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"Figuras guardadas en {carpeta}")


# ----------------------------------------------------------------------------
# 2. ACUERDO ENTRE EVALUADORES
# ----------------------------------------------------------------------------
def nivel_desde_factores(f):
    """f: cadena de 9 caracteres 0/1 (V1 V2 V3 E1 E2 E3 C1 C2 C3). Regla de la escala revisada."""
    n_ve = sum(1 for x in f[:6] if x == "1")
    if "1" in f[6:] or n_ve >= 3:
        return "Alto"
    return "Medio" if n_ve >= 1 else "Bajo"


def leer_evaluaciones(ruta):
    """Lee el CSV descargado de la página (comas, punto y coma o tabulaciones). Recalcula el nivel."""
    df = pd.read_csv(ruta, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df["tramo"] = df["tramo"].str.strip().str.replace("_", "-").str.replace("–", "-")
    cols = ["V1", "V2", "V3", "E1", "E2", "E3", "C1", "C2", "C3"]
    df["factores"] = df[cols].astype(str).apply(lambda r: "".join(x.strip() for x in r), axis=1)
    df["nivel"] = df["factores"].apply(nivel_desde_factores)
    return df


def _kappa(a, b, ponderado=False):
    k = len(NIVELES)
    idx = {n: i for i, n in enumerate(NIVELES)}
    m = np.zeros((k, k))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    N = m.sum()
    if N == 0:
        return np.nan, m
    r, c = m.sum(1) / N, m.sum(0) / N
    W = np.array([[abs(i - j) / (k - 1) if ponderado else float(i != j) for j in range(k)] for i in range(k)])
    po, pe = 1 - (W * m / N).sum(), 1 - (W * np.outer(r, c)).sum()
    return (np.nan if pe == 1 else (po - pe) / (1 - pe)), m


def _interpretar(k):
    if np.isnan(k): return "no definido"
    return ("escaso" if k < .21 else "débil" if k < .41 else "moderado" if k < .61
            else "sustancial" if k < .81 else "casi perfecto")


def acuerdo(rutaA, rutaB, remuestreos=2000, semilla=1):
    A, B = leer_evaluaciones(rutaA), leer_evaluaciones(rutaB)
    nA, nB = A["evaluador"].iloc[0], B["evaluador"].iloc[0]
    M = A[["tramo", "nivel"]].merge(B[["tramo", "nivel"]], on="tramo", suffixes=("_A", "_B"))
    a, b = M["nivel_A"].tolist(), M["nivel_B"].tolist()
    N = len(M)
    po = np.mean([x == y for x, y in zip(a, b)])
    k, mat = _kappa(a, b)
    kw, _ = _kappa(a, b, ponderado=True)
    rng = np.random.default_rng(semilla)
    bs = []
    for _ in range(remuestreos):                     # IC 95 % por remuestreo (bootstrap)
        i = rng.integers(0, N, N)
        v, _ = _kappa([a[j] for j in i], [b[j] for j in i])
        if not np.isnan(v): bs.append(v)
    ic = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if bs else (np.nan, np.nan)
    dis = M[M.nivel_A != M.nivel_B]
    print("=" * 66)
    print(f"ACUERDO ENTRE EVALUADORES: {nA} vs {nB}")
    print("=" * 66)
    print(f"Tramos evaluados por A: {len(A)} | por B: {len(B)} | en común: {N}")
    print(f"Acuerdo observado: {100 * po:.1f} %")
    print(f"Kappa de Cohen: {k:.2f} ({_interpretar(k)}) | IC 95 %: {ic[0]:.2f} a {ic[1]:.2f}")
    print(f"Kappa ponderado lineal: {kw:.2f} ({_interpretar(kw)})")
    print("\nMatriz (filas = A, columnas = B):")
    print(pd.DataFrame(mat.astype(int), index=NIVELES, columns=NIVELES).to_string())
    print(f"\nDesacuerdos ({len(dis)}): " + (", ".join(f"{t} ({x}/{y})" for t, x, y in
          zip(dis.tramo, dis.nivel_A, dis.nivel_B)) or "ninguno"))
    if N < 10 or np.isnan(k):
        print("\nAviso: con pocos tramos en común o sin variación de niveles el kappa no es confiable.")
    return dict(N=N, po=po, kappa=k, kappa_w=kw, ic=ic, desacuerdos=dis)


# ----------------------------------------------------------------------------
# 3. APLICAR NIVELES VALIDADOS Y RECALCULAR TODO
# ----------------------------------------------------------------------------
def consenso(ruta, carpeta):
    C = leer_evaluaciones(ruta)
    previos = {f"{i}-{j}": r for i, j, d, r in ves.ARISTAS}
    nuevo = dict(zip(C["tramo"], C["nivel"]))
    faltan = [t for t in previos if t not in nuevo]
    if faltan:
        print("Aviso: sin evaluación de consenso para los tramos:", ", ".join(faltan), "(se mantiene el nivel previo)")
    a = [previos[t] for t in previos if t in nuevo]
    b = [nuevo[t] for t in previos if t in nuevo]
    k, mat = _kappa(a, b)
    cambian = [t for t in previos if t in nuevo and previos[t] != nuevo[t]]
    print("=" * 66)
    print("NIVELES PRELIMINARES (IA) vs CONSENSO VALIDADO")
    print("=" * 66)
    print(f"Tramos comparados: {len(a)} | cambian de nivel: {len(cambian)} ({100 * len(cambian) / max(len(a), 1):.1f} %)")
    print(f"Kappa preliminar vs consenso: {k:.2f} ({_interpretar(k)})")
    print(pd.DataFrame(mat.astype(int), index=[f"prelim {n}" for n in NIVELES],
                       columns=[f"consenso {n}" for n in NIVELES]).to_string())
    print("Tramos que cambian:", ", ".join(f"{t} ({previos[t]}→{nuevo[t]})" for t in cambian) or "ninguno")
    # recalcular con los niveles validados (modifica la lista en memoria, no el archivo)
    ves.ARISTAS[:] = [(i, j, d, nuevo.get(f"{i}-{j}", r)) for i, j, d, r in ves.ARISTAS]
    ves.CARPETA = carpeta
    os.makedirs(carpeta, exist_ok=True)
    print(f"\nRecalculando todos los resultados con los niveles validados → {carpeta}\n")
    ves.main()
    figuras_articulo(os.path.join(carpeta, "figuras_articulo"))   # figuras con los niveles validados


# ----------------------------------------------------------------------------
# 4. VERIFICACIÓN EN CAMPO   (CSV: tramo, nivel_previo, nivel_campo)
# ----------------------------------------------------------------------------
def campo(ruta):
    df = pd.read_csv(ruta, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    df["tramo"] = df["tramo"].str.strip().str.replace("_", "-")
    a, b = df["nivel_previo"].str.strip().str.capitalize().tolist(), df["nivel_campo"].str.strip().str.capitalize().tolist()
    po = np.mean([x == y for x, y in zip(a, b)])
    k, mat = _kappa(a, b)
    print("=" * 66)
    print("VERIFICACIÓN EN CAMPO")
    print("=" * 66)
    print(f"Tramos verificados: {len(df)} | coinciden: {int(po * len(df))} ({100 * po:.1f} %)")
    print(f"Kappa previo vs campo: {k:.2f} ({_interpretar(k)})")
    print(pd.DataFrame(mat.astype(int), index=[f"previo {n}" for n in NIVELES], columns=[f"campo {n}" for n in NIVELES]).to_string())
    dif = df[[x != y for x, y in zip(a, b)]]
    print("Diferencias:", ", ".join(f"{t} ({x}→{y})" for t, x, y in zip(dif.tramo, dif.nivel_previo, dif.nivel_campo)) or "ninguna")


# ----------------------------------------------------------------------------
# 5. PRUEBA DE CAMINATA  (CSV: esquina, participante, distancia_modelo_m, tiempo_s)
# ----------------------------------------------------------------------------
def caminata(ruta, v_modelo=1.2):
    df = pd.read_csv(ruta, sep=None, engine="python", encoding="utf-8-sig")
    df["velocidad"] = df["distancia_modelo_m"] / df["tiempo_s"]
    df["tiempo_modelo_s"] = df["distancia_modelo_m"] / v_modelo
    df["error_pct"] = 100 * (df["tiempo_modelo_s"] - df["tiempo_s"]) / df["tiempo_s"]
    print("=" * 66)
    print("PRUEBA DE CAMINATA")
    print("=" * 66)
    print(f"Registros: {len(df)} | velocidad media: {df.velocidad.mean():.2f} m/s (DE {df.velocidad.std():.2f}; "
          f"mín {df.velocidad.min():.2f}, máx {df.velocidad.max():.2f})")
    print(f"Error medio del tiempo del modelo ({v_modelo} m/s): {df.error_pct.mean():+.1f} % "
          f"(negativo = el modelo subestima el tiempo real)")
    if "participante" in df.columns:
        print(df.groupby("participante")["velocidad"].agg(["count", "mean"]).round(2).to_string())


# ----------------------------------------------------------------------------
# 6. USABILIDAD (SUS)   (CSV: columnas p1..p10 con respuestas 1-5)
# ----------------------------------------------------------------------------
def sus(ruta):
    df = pd.read_csv(ruta, sep=None, engine="python", encoding="utf-8-sig")
    P = df[[f"p{i}" for i in range(1, 11)]].astype(float)
    pun = (sum(P[f"p{i}"] - 1 for i in (1, 3, 5, 7, 9)) + sum(5 - P[f"p{i}"] for i in (2, 4, 6, 8, 10))) * 2.5
    n = len(pun)
    m, de = pun.mean(), pun.std(ddof=1)
    ic = 1.96 * de / np.sqrt(n) if n > 1 else np.nan   # IC aproximado; con n pequeño usar t de Student
    print("=" * 66)
    print("USABILIDAD (SUS)")
    print("=" * 66)
    print(f"Participantes: {n} | SUS medio: {m:.1f} (DE {de:.1f}; IC95 % aprox. {m - ic:.1f} a {m + ic:.1f})")
    print(f"Mínimo {pun.min():.1f} | mediana {pun.median():.1f} | máximo {pun.max():.1f}")
    print("Referencia usada con frecuencia: 68 puntos. Verifique la cita antes de usarla en el artículo.")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__); sys.exit(0)
    cmd = a[0]
    if cmd == "figuras":
        figuras_articulo(a[1] if len(a) > 1 else os.path.join(AQUI, "figuras_articulo"))
    elif cmd == "kappa" and len(a) == 3:
        acuerdo(a[1], a[2])
    elif cmd == "consenso" and len(a) >= 2:
        consenso(a[1], a[2] if len(a) > 2 else os.path.join(AQUI, "resultados_consenso"))
    elif cmd == "campo" and len(a) == 2:
        campo(a[1])
    elif cmd == "caminata" and len(a) == 2:
        caminata(a[1])
    elif cmd == "sus" and len(a) == 2:
        sus(a[1])
    else:
        print(__doc__)
