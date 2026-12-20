"""ECDFs exploratórias da Fase 1 (servidores no período completo e dupla no treino).

Uso:
    .venv\\Scripts\\python.exe -B scripts/ecdf_eda.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from auditar_base import BASE, MEDIDAS, RAIZ, preparar

DESTINO = RAIZ / "docs/fase_1"
CLIENTES = ("client10", "client12")

CORES_SERVIDOR = {
    "server01": "#0072B2",
    "server02": "#D55E00",
    "server03": "#008766",
    "server04": "#8A4C91",
    "server05": "#A66C00",
    "server06": "#17466B",
    "server07": "#4D5B66",
}

CORES_CLIENTE = {
    "client10": "#D55E00",
    "client12": "#0072B2",
}

ROTULOS_MEDIDA = {
    "download_mbps": ("Vazão de download", "Mbps"),
    "upload_mbps": ("Vazão de upload", "Mbps"),
    "rtt_download_ms": ("RTT de download", "ms"),
    "rtt_upload_ms": ("RTT de upload", "ms"),
    "perda_pct": ("Perda de pacotes", "%"),
}


def ecdf(valores):
    arr = np.sort(np.asarray(valores, dtype=float))
    y = np.arange(1, len(arr) + 1) / len(arr)
    return arr, y


def carregar():
    servidores_comp = defaultdict(lambda: defaultdict(list))
    dupla_treino = defaultdict(lambda: defaultdict(list))
    dupla_srv_treino = defaultdict(lambda: defaultdict(list))

    with BASE.open(encoding="utf-8", newline="") as arquivo:
        for linha in csv.DictReader(arquivo):
            _, periodo, medidas = preparar(linha)
            cliente = linha["client"]
            servidor = linha["server"]
            for nome, valor in medidas.items():
                if valor is None:
                    continue
                v = float(valor)
                servidores_comp[servidor][nome].append(v)
                if periodo == "treino" and cliente in CLIENTES:
                    dupla_treino[cliente][nome].append(v)
                    dupla_srv_treino[cliente, servidor][nome].append(v)
    return servidores_comp, dupla_treino, dupla_srv_treino


def estilizar_eixo(ax, titulo, xlabel, is_loss=False):
    ax.set_title(titulo, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylim(-0.02, 1.03)
    ax.set_yticks([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    ax.set_yticklabels(["0%", "10%", "25%", "50%", "75%", "90%", "100%"], fontsize=8.5)
    for ref in (0.10, 0.50, 0.90):
        ax.axhline(ref, color="#B0B8C1", ls=":", lw=0.8, zorder=1)
    if is_loss:
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlim(left=-0.001)
        ax.set_xlabel(f"{xlabel} (escala symlog, limiar 0,01%)", fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)


def plotar_ecdf_servidores(servidores_comp):
    fig, eixos = plt.subplots(2, 3, figsize=(13.5, 7.8))
    eixos_flat = eixos.ravel()
    ordem = list(ROTULOS_MEDIDA.keys())

    for idx, nome in enumerate(ordem):
        ax = eixos_flat[idx]
        titulo, unidade = ROTULOS_MEDIDA[nome]
        for servidor in sorted(CORES_SERVIDOR):
            vals = servidores_comp[servidor][nome]
            x, y = ecdf(vals)
            lw = 2.2 if servidor == "server07" else 1.5
            ls = "--" if servidor == "server07" else "-"
            ax.step(x, y, where="post", label=f"{servidor} (n={len(vals)})",
                    color=CORES_SERVIDOR[servidor], lw=lw, ls=ls, alpha=0.9)
        estilizar_eixo(ax, titulo, unidade, is_loss=(nome == "perda_pct"))
        if idx % 3 == 0:
            ax.set_ylabel("Proporção acumulada (ECDF)", fontsize=9.5)

    # Último painel livre vira legenda limpa
    ax_leg = eixos_flat[5]
    ax_leg.axis("off")
    handles, labels = eixos_flat[0].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="center left", frameon=False, fontsize=10,
                  title="Servidores (período completo)", title_fontsize=10.5)

    fig.suptitle("ECDF das cinco medidas por servidor (período completo, 01–30/08/2025)",
                 x=0.05, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    fig.savefig(DESTINO / "ecdf_servidores_completo.png", dpi=170)
    plt.close(fig)


def plotar_ecdf_dupla(dupla_treino):
    fig, eixos = plt.subplots(2, 3, figsize=(13.5, 7.8))
    eixos_flat = eixos.ravel()
    ordem = list(ROTULOS_MEDIDA.keys())

    for idx, nome in enumerate(ordem):
        ax = eixos_flat[idx]
        titulo, unidade = ROTULOS_MEDIDA[nome]
        for cliente in CLIENTES:
            vals = dupla_treino[cliente][nome]
            x, y = ecdf(vals)
            ax.step(x, y, where="post", label=f"{cliente} (n={len(vals)})",
                    color=CORES_CLIENTE[cliente], lw=2.0, alpha=0.92)
        estilizar_eixo(ax, titulo, unidade, is_loss=(nome == "perda_pct"))
        if nome in ("rtt_download_ms", "rtt_upload_ms"):
            ax.axvspan(50, 180, color="#E0E6ED", alpha=0.45, zorder=0,
                       label="Faixa intermediária 50–180 ms" if nome == "rtt_download_ms" else None)
        if idx % 3 == 0:
            ax.set_ylabel("Proporção acumulada (ECDF)", fontsize=9.5)

    ax_leg = eixos_flat[5]
    ax_leg.axis("off")
    handles, labels = eixos_flat[2].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="center left", frameon=False, fontsize=10.5,
                  title="Dupla no treino (< 23/08/2025 UTC)", title_fontsize=10.5)

    fig.suptitle("ECDF das cinco medidas: client10 vs. client12 no treino",
                 x=0.05, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    fig.savefig(DESTINO / "ecdf_dupla_treino.png", dpi=170)
    plt.close(fig)


def imprimir_diagnostico(servidores_comp, dupla_treino):
    print("=== Diagnóstico ECDF: Servidores (período completo) ===")
    for srv in sorted(CORES_SERVIDOR):
        r_dl = np.array(servidores_comp[srv]["rtt_download_ms"])
        r_ul = np.array(servidores_comp[srv]["rtt_upload_ms"])
        dl = np.array(servidores_comp[srv]["download_mbps"])
        ul = np.array(servidores_comp[srv]["upload_mbps"])
        loss = np.array(servidores_comp[srv]["perda_pct"])
        pct_rtt_gt100 = 100 * np.mean(r_dl > 100)
        pct_rtt_mid = 100 * np.mean((r_dl >= 50) & (r_dl <= 180))
        pct_loss_gt1 = 100 * np.mean(loss > 1.0)
        print(f"{srv}: n_dl={len(dl)} | DL(P05={np.quantile(dl,0.05):.1f}, P50={np.median(dl):.1f}, P90={np.quantile(dl,0.9):.1f}) "
              f"| UL(P50={np.median(ul):.1f}) | RTT_DL(P50={np.median(r_dl):.1f}, P90={np.quantile(r_dl,0.9):.1f}, P99={np.quantile(r_dl,0.99):.1f}, >100ms={pct_rtt_gt100:.1f}%, 50-180={pct_rtt_mid:.1f}%) "
              f"| RTT_UL(P50={np.median(r_ul):.1f}, P90={np.quantile(r_ul,0.9):.1f}) | Loss(>1%={pct_loss_gt1:.1f}%, P90={np.quantile(loss,0.9):.3f}%, P99={np.quantile(loss,0.99):.2f}%)")

    print("\n=== Diagnóstico ECDF: Dupla no treino ===")
    for cli in CLIENTES:
        for nome in ROTULOS_MEDIDA:
            arr = np.array(dupla_treino[cli][nome])
            qs = np.quantile(arr, [0.05, 0.10, 0.50, 0.90, 0.95, 0.99])
            extra = ""
            if "rtt" in nome:
                mid = np.sum((arr >= 50) & (arr <= 180))
                extra = f" | em [50,180]ms: {mid}/{len(arr)} ({100*mid/len(arr):.2f}%)"
            elif nome == "perda_pct":
                z = np.sum(arr == 0)
                gt1 = np.sum(arr > 1.0)
                extra = f" | zeros={z}/{len(arr)} ({100*z/len(arr):.1f}%), >1%={gt1}/{len(arr)} ({100*gt1/len(arr):.1f}%)"
            print(f"{cli} {nome:16s}: P05={qs[0]:.3f} P10={qs[1]:.3f} P50={qs[2]:.3f} P90={qs[3]:.3f} P95={qs[4]:.3f} P99={qs[5]:.3f}{extra}")


if __name__ == "__main__":
    servidores_comp, dupla_treino, _ = carregar()
    plotar_ecdf_servidores(servidores_comp)
    plotar_ecdf_dupla(dupla_treino)
    imprimir_diagnostico(servidores_comp, dupla_treino)
