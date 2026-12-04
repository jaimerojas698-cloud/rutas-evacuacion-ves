#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimización de rutas de evacuación peatonal - Sector 2, Grupo 9 (Villa El Salvador)
====================================================================================

Reproduce y amplía el modelo del artículo:

  1. Construye el grafo no dirigido G=(V,E) con 27 nodos y 42 aristas (Tabla 3).
  2. Dijkstra desde el parque (nodo 0) con W = d + p  ("ruta segura").
  3. Dijkstra solo con distancia                       ("ruta más corta").
  4. Tabla de iteraciones del etiquetado (para el apéndice / validación manual).
  5. Análisis de sensibilidad de las penalizaciones.
  6. Carga por tramo y por nodo (OPCIÓN A: cada esquina aporta 1 evacuado).
  7. Simulación de bloqueos (colapso de un tramo) y resiliencia de la red.
  8. Figuras (PNG 300 dpi) y tablas (CSV).

Uso:
    pip install networkx matplotlib pandas numpy
    python evacuacion_VES.py

Todo se guarda en la carpeta ./resultados junto a este archivo.

Nota sobre el sentido: el grafo es no dirigido, por lo que correr Dijkstra
DESDE el parque equivale a hallar la ruta de cada esquina HACIA el parque.
"""

import os
import itertools
import heapq

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------
# 0. PARÁMETROS
# ----------------------------------------------------------------------------
DESTINO = 0                       # Parque del Sector 2 Grupo 9
PENALIZACION_BASE = {"Bajo": 0, "Medio": 25, "Alto": 60}   # Tabla 2 del artículo (m)
VELOCIDAD_MS = 1.2                # m/s, velocidad peatonal de referencia (1.0 - 1.4)
CARPETA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
os.makedirs(CARPETA, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. DATOS DE ENTRADA (Tabla 3 del artículo): (i, j, distancia_m, nivel_riesgo)
# ----------------------------------------------------------------------------
ARISTAS = [
    (1, 2, 101.65, "Medio"), (2, 3, 49.38, "Bajo"), (3, 4, 51.48, "Medio"),
    (4, 5, 99.86, "Bajo"), (1, 6, 52.69, "Bajo"), (6, 7, 52.51, "Medio"),
    (7, 8, 50.66, "Bajo"), (2, 8, 52.23, "Medio"), (4, 9, 52.44, "Medio"),
    (9, 10, 49.59, "Bajo"), (10, 14, 98.45, "Alto"), (10, 11, 50.43, "Alto"),
    (5, 11, 58.29, "Bajo"), (11, 15, 99.31, "Bajo"), (14, 15, 51.86, "Alto"),
    (7, 13, 98.56, "Alto"), (12, 13, 51.5, "Bajo"), (6, 12, 99.32, "Bajo"),
    (12, 16, 99.43, "Medio"), (16, 17, 52.04, "Medio"), (13, 17, 99.77, "Alto"),
    (17, 18, 48.69, "Medio"), (19, 20, 47.09, "Bajo"), (14, 20, 102.53, "Bajo"),
    (20, 21, 52.4, "Alto"), (15, 21, 100.89, "Bajo"), (21, 26, 50.0, "Bajo"),
    (25, 26, 99.92, "Bajo"), (19, 25, 50.66, "Alto"), (24, 25, 51.41, "Bajo"),
    (23, 24, 50.14, "Bajo"), (18, 23, 52.23, "Alto"), (16, 22, 51.69, "Medio"),
    (22, 23, 101.18, "Bajo"),
    # accesos directos al parque (nodo 0)
    (0, 3, 102.1, "Medio"), (0, 8, 50.0, "Alto"), (0, 9, 51.06, "Medio"),
    (0, 13, 50.88, "Bajo"), (0, 14, 47.69, "Bajo"), (0, 18, 48.62, "Alto"),
    (0, 19, 47.92, "Bajo"), (0, 24, 99.79, "Alto"),
]


def construir_grafo(penal=None, modo="aditivo", alfa=None, aristas=ARISTAS):
    """
    Construye el grafo con atributos:
      dist  : distancia real (m)
      riesgo: Bajo / Medio / Alto
      pen   : penalización (m)
      w     : peso total usado por Dijkstra

    modo="aditivo"        -> W = d + p          (modelo del artículo)
    modo="multiplicativo" -> W = d * (1 + alfa * r), r = 0,1,2 (Bajo, Medio, Alto)
    """
    penal = penal or PENALIZACION_BASE
    nivel = {"Bajo": 0, "Medio": 1, "Alto": 2}
    G = nx.Graph()
    for i, j, d, r in aristas:
        if modo == "aditivo":
            p = penal[r]
            w = d + p
        else:
            p = d * alfa * nivel[r]
            w = d + p
        G.add_edge(i, j, dist=d, riesgo=r, pen=p, w=w)
    return G


def validar_grafo(G):
    """Chequeos de consistencia que conviene reportar en el artículo."""
    print("=" * 70)
    print("VALIDACIÓN DEL GRAFO")
    print("=" * 70)
    print(f"Nodos: {G.number_of_nodes()} | Aristas: {G.number_of_edges()}")
    print(f"Conexo: {nx.is_connected(G)}")
    print(f"Grado del nodo 0 (accesos al parque): {G.degree(DESTINO)}")
    grados = dict(G.degree())
    print("Grados:", dict(sorted(grados.items())))
    print()


# ----------------------------------------------------------------------------
# 2. RUTAS: DIJKSTRA
# ----------------------------------------------------------------------------
def rutas_desde_destino(G, peso):
    """Dijkstra desde el parque. Devuelve (costos, rutas) con rutas nodo->parque."""
    costos, caminos = nx.single_source_dijkstra(G, DESTINO, weight=peso)
    # nx devuelve parque->nodo; invertimos para leer nodo->parque
    rutas = {n: list(reversed(p)) for n, p in caminos.items()}
    return costos, rutas


def suma_atributo(G, ruta, atributo):
    return sum(G[ruta[k]][ruta[k + 1]][atributo] for k in range(len(ruta) - 1))


def tabla_resultados(G):
    c_seg, r_seg = rutas_desde_destino(G, "w")
    c_cor, r_cor = rutas_desde_destino(G, "dist")
    filas = []
    for n in sorted(G.nodes):
        if n == DESTINO:
            continue
        d_seg = suma_atributo(G, r_seg[n], "dist")
        d_cor = c_cor[n]
        pen_seg = suma_atributo(G, r_seg[n], "pen")
        pen_cor = suma_atributo(G, r_cor[n], "pen")
        filas.append({
            "Nodo": n,
            "Ruta segura (nodo→parque)": " → ".join(map(str, r_seg[n])),
            "Costo ponderado W (m)": round(c_seg[n], 2),
            "Distancia real ruta segura (m)": round(d_seg, 2),
            "Tiempo ruta segura (min)": round(d_seg / VELOCIDAD_MS / 60, 2),
            "Ruta más corta (nodo→parque)": " → ".join(map(str, r_cor[n])),
            "Distancia ruta más corta (m)": round(d_cor, 2),
            "Penalización acumulada ruta más corta (m)": round(pen_cor, 2),
            "Penalización acumulada ruta segura (m)": round(pen_seg, 2),
            "¿Cambia la ruta?": "Sí" if r_seg[n] != r_cor[n] else "No",
            "Desvío adicional (%)": round(100 * (d_seg - d_cor) / d_cor, 1),
            "Reducción de exposición al riesgo (m)": round(pen_cor - pen_seg, 2),
        })
    return pd.DataFrame(filas), r_seg, r_cor, c_seg


# ----------------------------------------------------------------------------
# 3. TABLA DE ITERACIONES (etiquetado manual de Dijkstra, para el apéndice)
# ----------------------------------------------------------------------------
def dijkstra_etiquetado(G, peso="w"):
    """
    Dijkstra con etiquetas [w, predecesor]. Registra cada iteración:
    nodo que se vuelve permanente y qué etiquetas provisionales se actualizan.
    """
    etiqueta = {n: (np.inf, None) for n in G.nodes}
    etiqueta[DESTINO] = (0.0, None)
    permanentes = []
    registro = []
    pendientes = set(G.nodes)
    it = 0
    while pendientes:
        # nodo provisional con menor costo
        u = min(pendientes, key=lambda n: etiqueta[n][0])
        if np.isinf(etiqueta[u][0]):
            break
        pendientes.remove(u)
        permanentes.append(u)
        it += 1
        cambios = []
        for v in G.neighbors(u):
            if v in pendientes:
                nuevo = etiqueta[u][0] + G[u][v][peso]
                if nuevo < etiqueta[v][0] - 1e-12:
                    etiqueta[v] = (nuevo, u)
                    cambios.append(f"{v}:[{nuevo:.2f},{u}]")
        registro.append({
            "Iteración": it,
            "Nodo permanente": u,
            "Etiqueta permanente [w, pred]": f"[{etiqueta[u][0]:.2f}, {etiqueta[u][1] if etiqueta[u][1] is not None else '-'}]",
            "Etiquetas provisionales actualizadas": "; ".join(cambios) if cambios else "—",
        })
    return pd.DataFrame(registro)


# ----------------------------------------------------------------------------
# 4. SENSIBILIDAD DE LAS PENALIZACIONES
# ----------------------------------------------------------------------------
def n_rutas_distintas(r_a, r_b):
    return sum(1 for n in r_a if n != DESTINO and r_a[n] != r_b[n])


def sensibilidad_aditiva(r_base, r_corta):
    """
    Barrido de (p_medio, p_alto). Para cada par cuenta cuántas rutas
    cambian respecto del modelo base (25/60) y respecto de la distancia pura.
    """
    p_medios = [0, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100]
    p_altos = [0, 10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300]
    filas = []
    for pm, pa in itertools.product(p_medios, p_altos):
        if pa < pm:      # por coherencia: riesgo alto >= riesgo medio
            continue
        G = construir_grafo({"Bajo": 0, "Medio": pm, "Alto": pa})
        _, r = rutas_desde_destino(G, "w")
        filas.append({
            "p_medio": pm, "p_alto": pa,
            "rutas_distintas_vs_base": n_rutas_distintas(r, r_base),
            "rutas_distintas_vs_distancia_pura": n_rutas_distintas(r, r_corta),
        })
    return pd.DataFrame(filas)


def sensibilidad_multiplicativa(r_base, r_corta):
    """Modelo alternativo W = d·(1 + α·r): la penalización es proporcional a la longitud."""
    filas = []
    for alfa in [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]:
        G = construir_grafo(modo="multiplicativo", alfa=alfa)
        _, r = rutas_desde_destino(G, "w")
        filas.append({
            "alfa": alfa,
            "rutas_distintas_vs_base_aditivo": n_rutas_distintas(r, r_base),
            "rutas_distintas_vs_distancia_pura": n_rutas_distintas(r, r_corta),
        })
    return pd.DataFrame(filas)


def estabilidad_por_nodo(df_sens_pares, r_base):
    """
    Para cada nodo, % de escenarios (con riesgo > 0) en que conserva la
    ruta del modelo base. Identifica los nodos cuya ruta es sensible al parámetro.
    """
    conteo = {n: 0 for n in r_base if n != DESTINO}
    total = 0
    for _, fila in df_sens_pares.iterrows():
        if fila["p_medio"] == 0 and fila["p_alto"] == 0:
            continue
        G = construir_grafo({"Bajo": 0, "Medio": fila["p_medio"], "Alto": fila["p_alto"]})
        _, r = rutas_desde_destino(G, "w")
        total += 1
        for n in conteo:
            if r[n] == r_base[n]:
                conteo[n] += 1
    return pd.DataFrame({
        "Nodo": list(conteo),
        "% escenarios con la misma ruta base": [round(100 * v / total, 1) for v in conteo.values()],
    }).sort_values("% escenarios con la misma ruta base")


# ----------------------------------------------------------------------------
# 5. CARGA POR TRAMO (OPCIÓN A: cada esquina = 1 evacuado)
# ----------------------------------------------------------------------------
def carga_aristas(G, rutas):
    carga = {tuple(sorted(e)): 0 for e in G.edges}
    carga_nodo = {n: 0 for n in G.nodes}
    for n, ruta in rutas.items():
        if n == DESTINO:
            continue
        for k in range(len(ruta) - 1):
            carga[tuple(sorted((ruta[k], ruta[k + 1])))] += 1
        for v in ruta[:-1]:               # el origen y los intermedios soportan el flujo
            carga_nodo[v] += 1
    return carga, carga_nodo


def tabla_carga(G, carga_seg, carga_cor):
    filas = []
    for (i, j), c in carga_seg.items():
        filas.append({
            "Arista": f"{i} - {j}", "Riesgo": G[i][j]["riesgo"],
            "Distancia (m)": G[i][j]["dist"],
            "Evacuados (ruta segura)": c,
            "Evacuados (ruta más corta)": carga_cor[(i, j)],
        })
    df = pd.DataFrame(filas).sort_values("Evacuados (ruta segura)", ascending=False)
    return df


# ----------------------------------------------------------------------------
# 6. SIMULACIÓN DE BLOQUEOS
# ----------------------------------------------------------------------------
def simular_bloqueos(G, c_base):
    """
    Elimina, de a una, cada arista (colapso de muro, escombros, etc.) y recalcula.
    Métricas: nodos aislados, aumento medio y máximo del costo ponderado.
    """
    filas = []
    for (i, j) in list(G.edges):
        H = G.copy()
        H.remove_edge(i, j)
        costos, _ = nx.single_source_dijkstra(H, DESTINO, weight="w")
        aislados = [n for n in G.nodes if n not in costos]
        aumentos = [costos[n] - c_base[n] for n in costos if n != DESTINO]
        filas.append({
            "Arista bloqueada": f"{i} - {j}",
            "Riesgo": G[i][j]["riesgo"],
            "Nodos aislados": len(aislados),
            "Nodos con ruta peor": sum(1 for a in aumentos if a > 1e-9),
            "Aumento medio de costo (m)": round(float(np.mean(aumentos)), 2),
            "Aumento máximo de costo (m)": round(float(np.max(aumentos)), 2),
            "Aumento total de costo (m)": round(float(np.sum(aumentos)), 2),
        })
    df = pd.DataFrame(filas).sort_values(
        ["Nodos aislados", "Aumento total de costo (m)"], ascending=False)
    return df


def simular_bloqueo_accesos(G, c_base):
    """Cierra cada uno de los 8 accesos al parque, y también los 2 accesos más usados a la vez."""
    accesos = [(DESTINO, v) for v in G.neighbors(DESTINO)]
    filas = []
    for (i, j) in accesos:
        H = G.copy()
        H.remove_edge(i, j)
        costos, _ = nx.single_source_dijkstra(H, DESTINO, weight="w")
        aum = [costos[n] - c_base[n] for n in costos if n != DESTINO]
        filas.append({
            "Acceso cerrado": f"0 - {j}",
            "Nodos aislados": G.number_of_nodes() - len(costos),
            "Nodos con ruta peor": sum(1 for a in aum if a > 1e-9),
            "Aumento medio de costo (m)": round(float(np.mean(aum)), 2),
            "Aumento máximo de costo (m)": round(float(np.max(aum)), 2),
        })
    return pd.DataFrame(filas).sort_values("Aumento medio de costo (m)", ascending=False)


# ----------------------------------------------------------------------------
# 7. FIGURAS
# ----------------------------------------------------------------------------
COLOR_RIESGO = {"Bajo": "#2E8B57", "Medio": "#E0A100", "Alto": "#C0392B"}


def disposicion(G):
    """
    Layout esquemático: stress-majorization con las distancias reales como
    longitudes de arista (aprox. geométrica). Es un esquema, no un plano a escala.
    """
    pos = nx.kamada_kawai_layout(G, weight="dist")
    return pos


def _dibujar_base(G, pos, ax, etiquetas_peso=True):
    for i, j, d in G.edges(data=True):
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                color=COLOR_RIESGO[d["riesgo"]], lw=2.2, alpha=0.9, zorder=1)
    nx.draw_networkx_nodes(G, pos, nodelist=[n for n in G if n != DESTINO],
                           node_color="white", edgecolors="black", node_size=520, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=[DESTINO], node_color="#1F6FEB",
                           edgecolors="black", node_size=1100, node_shape="s", ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=9, ax=ax,
                            labels={n: str(n) for n in G if n != DESTINO})
    nx.draw_networkx_labels(G, pos, labels={DESTINO: "P"}, font_color="white",
                            font_size=12, font_weight="bold", ax=ax)
    if etiquetas_peso:
        lab = {(i, j): f"{d['w']:.0f}" for i, j, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=lab, font_size=6.5, ax=ax,
                                     bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))


def leyenda_riesgo(ax, extra=None):
    h = [Line2D([0], [0], color=c, lw=3, label=f"Riesgo {k.lower()} (+{PENALIZACION_BASE[k]} m)")
         for k, c in COLOR_RIESGO.items()]
    h.append(Line2D([0], [0], marker="s", color="w", markerfacecolor="#1F6FEB",
                    markeredgecolor="k", markersize=11, label="P = Parque (destino)"))
    if extra:
        h += extra
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3,
              fontsize=8, framealpha=0.95)


def fig_grafo(G, pos):
    fig, ax = plt.subplots(figsize=(9, 8))
    _dibujar_base(G, pos, ax)
    leyenda_riesgo(ax)
    ax.set_title("Fig. 1. Grafo de evacuación del Sector 2, Grupo 9\n"
                 "(etiquetas = peso total W = d + p, en metros; disposición esquemática)", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA, "fig1_grafo.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_rutas(G, pos, r_seg, r_cor):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
    for ax, rutas, titulo in [(axes[0], r_cor, "(a) Ruta más corta (solo distancia)"),
                              (axes[1], r_seg, "(b) Ruta segura (distancia + riesgo)")]:
        _dibujar_base(G, pos, ax, etiquetas_peso=False)
        usadas = set()
        for n, r in rutas.items():
            for k in range(len(r) - 1):
                usadas.add(tuple(sorted((r[k], r[k + 1]))))
        for (i, j) in usadas:
            ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                    color="black", lw=4.5, alpha=0.55, zorder=0)
        cambian = [n for n in r_seg if n != DESTINO and r_seg[n] != r_cor[n]]
        if ax is axes[1]:
            nx.draw_networkx_nodes(G, pos, nodelist=cambian, node_color="#FFD1D1",
                                   edgecolors="#C0392B", linewidths=2.5, node_size=620, ax=ax)
            nx.draw_networkx_labels(G, pos, labels={n: str(n) for n in cambian}, font_size=9, ax=ax)
        ax.set_title(titulo, fontsize=11)
        ax.axis("off")
    leyenda_riesgo(axes[1], extra=[
        Line2D([0], [0], color="black", lw=4.5, alpha=0.55, label="Tramos usados por alguna ruta"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFD1D1", markeredgecolor="#C0392B",
               markeredgewidth=2, markersize=11, label="Nodo cuya ruta cambia"),
    ])
    fig.suptitle("Fig. 2. Árbol de rutas óptimas hacia el parque: distancia pura vs. ponderada por riesgo", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA, "fig2_rutas.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_carga(G, pos, carga_seg):
    fig, ax = plt.subplots(figsize=(9, 8))
    maxc = max(carga_seg.values())
    for (i, j), c in carga_seg.items():
        if c == 0:
            ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]], color="#BBBBBB",
                    lw=1, ls="--", zorder=1)
        else:
            ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                    color=plt.cm.YlOrRd(0.25 + 0.75 * c / maxc), lw=1.5 + 9 * c / maxc, zorder=2,
                    solid_capstyle="round")
            mx, my = (pos[i][0] + pos[j][0]) / 2, (pos[i][1] + pos[j][1]) / 2
            ax.text(mx, my, str(c), fontsize=8, ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    nx.draw_networkx_nodes(G, pos, nodelist=[n for n in G if n != DESTINO], node_color="white",
                           edgecolors="black", node_size=420, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=[DESTINO], node_color="#1F6FEB", edgecolors="black",
                           node_size=1100, node_shape="s", ax=ax)
    nx.draw_networkx_labels(G, pos, labels={n: str(n) for n in G if n != DESTINO}, font_size=8, ax=ax)
    nx.draw_networkx_labels(G, pos, labels={DESTINO: "P"}, font_color="white", font_size=12,
                            font_weight="bold", ax=ax)
    ax.set_title("Fig. 3. Carga por tramo (nº de esquinas cuya ruta segura usa el tramo)\n"
                 "Supuesto de la opción A: cada esquina aporta 1 evacuado", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA, "fig3_carga.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_sensibilidad(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, col, tit in [(axes[0], "rutas_distintas_vs_base", "(a) Rutas distintas respecto del modelo base (25/60)"),
                         (axes[1], "rutas_distintas_vs_distancia_pura", "(b) Rutas distintas respecto de la distancia pura")]:
        pv = df.pivot(index="p_medio", columns="p_alto", values=col).sort_index(ascending=False)
        im = ax.imshow(pv.values, cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(pv.columns)))
        ax.set_xticklabels(pv.columns)
        ax.set_yticks(range(len(pv.index)))
        ax.set_yticklabels(pv.index)
        for a in range(pv.shape[0]):
            for b in range(pv.shape[1]):
                v = pv.values[a, b]
                if not np.isnan(v):
                    ax.text(b, a, int(v), ha="center", va="center", fontsize=8,
                            color="white" if v > pv.values[~np.isnan(pv.values)].max() / 2 else "black")
        ax.set_xlabel("Penalización riesgo ALTO (m)")
        ax.set_ylabel("Penalización riesgo MEDIO (m)")
        ax.set_title(tit, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8, label="N.º de nodos (de 26)")
    fig.suptitle("Fig. 4. Sensibilidad de las rutas óptimas a la escala de penalización", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA, "fig4_sensibilidad.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_bloqueos(df, n=12):
    top = df.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    colores = [COLOR_RIESGO[r] for r in top["Riesgo"]]
    ax.barh(top["Arista bloqueada"], top["Aumento total de costo (m)"], color=colores)
    for y, (a, ais) in enumerate(zip(top["Aumento total de costo (m)"], top["Nodos aislados"])):
        ax.text(a, y, f"  {a:.0f}" + (f"  ({ais} aislados)" if ais else ""), va="center", fontsize=8)
    ax.set_xlabel("Aumento total del costo ponderado de las 26 rutas (m)")
    ax.set_title(f"Fig. 5. Tramos más críticos: impacto de su bloqueo (top {n})\n"
                 "(color = nivel de riesgo del tramo)", fontsize=10)
    ax.set_xlim(0, top["Aumento total de costo (m)"].max() * 1.22)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA, "fig5_bloqueos.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 8. PROGRAMA PRINCIPAL
# ----------------------------------------------------------------------------
def guardar(df, nombre):
    ruta = os.path.join(CARPETA, nombre)
    df.to_csv(ruta, index=False, encoding="utf-8-sig")   # utf-8-sig: Excel abre bien las tildes


def main():
    G = construir_grafo()
    validar_grafo(G)

    # --- Resultados principales
    df_res, r_seg, r_cor, c_seg = tabla_resultados(G)
    guardar(df_res, "tabla_resultados_rutas.csv")
    n_cambian = (df_res["¿Cambia la ruta?"] == "Sí").sum()
    print("=" * 70)
    print("RESULTADOS PRINCIPALES")
    print("=" * 70)
    print(f"Nodos cuya ruta cambia al incorporar el riesgo: {n_cambian} de {len(df_res)}")
    cam = df_res[df_res["¿Cambia la ruta?"] == "Sí"]
    if len(cam):
        print(f"Desvío adicional en esos nodos: {cam['Desvío adicional (%)'].min():.1f} % a "
              f"{cam['Desvío adicional (%)'].max():.1f} % (media {cam['Desvío adicional (%)'].mean():.1f} %)")
        print(f"Exposición al riesgo evitada: {cam['Reducción de exposición al riesgo (m)'].sum():.0f} m "
              f"de penalización acumulada en total")
    print(f"Costo ponderado máximo: {df_res['Costo ponderado W (m)'].max():.2f} m "
          f"(nodo {int(df_res.loc[df_res['Costo ponderado W (m)'].idxmax(), 'Nodo'])})")
    print(f"Tiempo máximo de evacuación (ruta segura, {VELOCIDAD_MS} m/s): "
          f"{df_res['Tiempo ruta segura (min)'].max():.2f} min")
    print()
    print(df_res[["Nodo", "Ruta segura (nodo→parque)", "Costo ponderado W (m)",
                  "Distancia real ruta segura (m)", "¿Cambia la ruta?", "Desvío adicional (%)"]]
          .to_string(index=False))
    print()

    # --- Iteraciones tipo "manual"
    df_it = dijkstra_etiquetado(G)
    guardar(df_it, "tabla_iteraciones_dijkstra.csv")
    # Control cruzado: el etiquetado propio debe coincidir con networkx
    ok = all(abs(float(f.split(",")[0].strip("[")) - c_seg[n]) < 0.01
             for n, f in zip(df_it["Nodo permanente"], df_it["Etiqueta permanente [w, pred]"]))
    print(f"Control cruzado etiquetado propio vs NetworkX: {'OK' if ok else 'DIFIERE'}")
    print()

    # --- Sensibilidad
    df_sa = sensibilidad_aditiva(r_seg, r_cor)
    guardar(df_sa, "sensibilidad_aditiva.csv")
    df_sm = sensibilidad_multiplicativa(r_seg, r_cor)
    guardar(df_sm, "sensibilidad_multiplicativa.csv")
    df_est = estabilidad_por_nodo(df_sa, r_seg)
    guardar(df_est, "estabilidad_por_nodo.csv")
    print("=" * 70)
    print("SENSIBILIDAD")
    print("=" * 70)
    con_riesgo = df_sa[(df_sa.p_medio + df_sa.p_alto) > 0]
    print(f"Escenarios evaluados (aditivo): {len(df_sa)}")
    print(f"Mediana de rutas distintas vs base: {con_riesgo['rutas_distintas_vs_base'].median():.0f} | "
          f"máx: {con_riesgo['rutas_distintas_vs_base'].max()}")
    print("\nModelo multiplicativo W = d·(1+α·r):")
    print(df_sm.to_string(index=False))
    print("\nNodos con ruta más sensible (menor % de escenarios con la ruta base):")
    print(df_est.head(8).to_string(index=False))
    print()

    # --- Carga
    carga_seg, carga_nodo_seg = carga_aristas(G, r_seg)
    carga_cor, _ = carga_aristas(G, r_cor)
    df_carga = tabla_carga(G, carga_seg, carga_cor)
    guardar(df_carga, "carga_por_tramo.csv")
    print("=" * 70)
    print("CARGA (opción A: 1 evacuado por esquina)")
    print("=" * 70)
    print(df_carga.head(10).to_string(index=False))
    print("\nReparto entre los accesos al parque (ruta segura):")
    for v in sorted(G.neighbors(DESTINO)):
        print(f"  Acceso 0-{v:<2d}: {carga_seg[(0, v)]:>2d} evacuados "
              f"({100 * carga_seg[(0, v)] / 26:.0f} %)")
    print()

    # --- Bloqueos
    df_blq = simular_bloqueos(G, c_seg)
    guardar(df_blq, "simulacion_bloqueos_tramos.csv")
    df_acc = simular_bloqueo_accesos(G, c_seg)
    guardar(df_acc, "simulacion_bloqueos_accesos.csv")
    print("=" * 70)
    print("RESILIENCIA ANTE BLOQUEOS")
    print("=" * 70)
    print(f"Tramos cuyo cierre aísla al menos un nodo: {(df_blq['Nodos aislados'] > 0).sum()} de {len(df_blq)}")
    print("\n10 tramos más críticos:")
    print(df_blq.head(10).to_string(index=False))
    print("\nCierre de accesos al parque:")
    print(df_acc.to_string(index=False))
    print()

    # --- Figuras
    pos = disposicion(G)
    fig_grafo(G, pos)
    fig_rutas(G, pos, r_seg, r_cor)
    fig_carga(G, pos, carga_seg)
    fig_sensibilidad(df_sa)
    fig_bloqueos(df_blq)
    print(f"Listo. Tablas y figuras guardadas en: {CARPETA}")


if __name__ == "__main__":
    main()
