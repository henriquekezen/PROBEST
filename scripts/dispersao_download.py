"""Dispersão e sensibilidade à composição dos pares de download no treino."""

import csv
from collections import defaultdict
from decimal import Decimal
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from auditar_base import BASE, RAIZ, preparar
from resumir_grupos import percentil

CLIENTES = ("client10", "client12")
DESTINO = RAIZ / "docs/fase_1"
ESTILOS = {
    "server01": ("#0072B2", "o"), "server02": ("#D55E00", "^"),
    "server03": ("#008766", "s"), "server04": ("#8A4C91", "D"),
    "server05": ("#A66C00", "v"), "server06": ("#17466B", "P"),
    "server07": ("#667681", "o"),
}


def selecionar(linhas):
    """Mantém a interface original da dispersão por servidor."""
    grupos, _, limiar = agrupar_treino(linhas)
    return grupos, limiar


def agrupar_treino(linhas):
    grupos = defaultdict(list)
    dias = defaultdict(list)
    rtts = []
    for linha in linhas:
        instante, periodo, medidas = preparar(linha)
        if periodo != "treino":
            continue
        rtt, vazao = medidas["rtt_download_ms"], medidas["download_mbps"]
        if rtt is not None:
            rtts.append(rtt)
            if vazao is not None and linha["client"] in CLIENTES:
                grupos[linha["client"], linha["server"]].append((rtt, vazao))
                dias[linha["client"], instante.date()].append((rtt, vazao))
    return grupos, dias, percentil(sorted(rtts), 90)


def estratos_comuns(grupos):
    """Não imputar estratos ausentes nem descartar pares silenciosamente."""
    indices = [{g for (cliente, g), pares in grupos.items() if cliente == c and pares}
               for c in CLIENTES]
    if not indices[0] or indices[0] != indices[1]:
        raise ValueError("Verifique a cobertura de dias e servidores nos dois clientes.")
    return sorted(indices[0])


def reponderar(grupos, dias):
    """Cada contraste é client12 menos client10. Dias e servidores são análises separadas."""
    servidores = estratos_comuns(grupos)
    datas = estratos_comuns(dias)
    a, b = CLIENTES
    totais = {c: sum(len(grupos[c, s]) for s in servidores) for c in CLIENTES}
    if any(totais[c] != sum(len(dias[c, d]) for d in datas) for c in CLIENTES):
        raise ValueError("Os recortes por dia e por servidor devem usar os mesmos pares.")
    detalhes = []
    for s in servidores:
        na, nb = len(grupos[a, s]), len(grupos[b, s])
        peso = Decimal(na + nb) / sum(totais.values())
        detalhes.append(dict(servidor=s, n_client10=na, n_client12=nb, peso=peso))

    resumo = [dict(ponderacao=nome, n_client10=totais[a], n_client12=totais[b],
                   servidores=len(servidores), dias_utc=len(datas))
              for nome in ("teste_individual", "servidor_comum", "dia_uniforme")]
    for i, medida in enumerate(("rtt_ms", "vazao_mbps")):
        medias = {(c, s): mean(par[i] for par in grupos[c, s])
                  for s in servidores for c in CLIENTES}
        for linha in detalhes:
            s = linha["servidor"]
            delta = medias[b, s] - medias[a, s]
            linha[f"delta_{medida}"] = delta
            linha[f"contribuicao_{medida}"] = linha["peso"] * delta
        for c in CLIENTES:
            campo = f"{c}_{medida}"
            resumo[0][campo] = mean(par[i] for s in servidores for par in grupos[c, s])
            resumo[1][campo] = sum(l["peso"] * medias[c, l["servidor"]] for l in detalhes)
            resumo[2][campo] = mean(mean(par[i] for par in dias[c, d]) for d in datas)
        for linha in resumo:
            linha[f"delta_{medida}"] = linha[f"{b}_{medida}"] - linha[f"{a}_{medida}"]
    return resumo, detalhes


def salvar_reponderacao(grupos, dias):
    resumo, detalhes = reponderar(grupos, dias)
    for nome, dados in [("reponderacao_download_treino", resumo),
                        ("contribuicoes_servidor_treino", detalhes)]:
        with (DESTINO / f"{nome}.csv").open("w", encoding="utf-8", newline="") as f:
            tabela = csv.DictWriter(f, fieldnames=list(dados[0]), lineterminator="\n")
            tabela.writeheader()
            tabela.writerows(dados)


def salvar_tabela(grupos, limiar):
    with (DESTINO / "dispersao_download_treino.csv").open("w", encoding="utf-8", newline="") as f:
        tabela = csv.writer(f, lineterminator="\n")
        tabela.writerow(["cliente", "servidor", "n_pares", "rtt_medio_ms", "rtt_mediano_ms",
                         "vazao_media_mbps", "vazao_mediana_mbps", "limiar_rtt_ms",
                         "n_acima_limiar", "vazao_media_acima_mbps", "vazao_media_ate_limiar_mbps"])
        for (cliente, servidor), pares in sorted(grupos.items()):
            rtts, vazoes = zip(*pares)
            acima = [v for r, v in pares if r > limiar]
            abaixo = [v for r, v in pares if r <= limiar]
            tabela.writerow([cliente, servidor, len(pares), mean(rtts), median(rtts),
                             mean(vazoes), median(vazoes), limiar, len(acima),
                             mean(acima) if acima else None, mean(abaixo) if abaixo else None])


def desenhar(grupos, limiar):
    fig, eixos = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    legenda = {}
    for eixo, cliente in zip(eixos, CLIENTES):
        total = 0
        for servidor, (cor, marcador) in ESTILOS.items():
            pares = grupos.get((cliente, servidor), [])
            if not pares:
                continue
            total += len(pares)
            rtts, vazoes = zip(*pares)
            pontos = eixo.scatter(rtts, vazoes, s=22, c=cor, marker=marcador, alpha=0.65,
                                  linewidths=0.3, edgecolors="white",
                                  zorder=2 if servidor == "server07" else 3)
            legenda[servidor] = pontos
        eixo.axvline(float(limiar), ls="--", lw=1, color="#48505A")
        eixo.set_title(f"{cliente}  ·  {total} testes", loc="left", fontsize=12)
        eixo.set_xlabel("RTT de download (ms)")
        eixo.set_axisbelow(True)
        eixo.grid(alpha=0.18)
        eixo.spines[["right", "top"]].set_visible(False)
    eixos[0].set_ylabel("Vazão de download (Mbps)")
    fig.suptitle("Vazão e RTT de download no treino", x=0.08, ha="left", fontsize=16)
    fig.legend(legenda.values(), legenda.keys(), loc="lower center", ncol=7, frameon=False,
               columnspacing=1.2, handletextpad=0.2, bbox_to_anchor=(0.5, 0.052))
    fig.text(0.5, 0.025, "Linha tracejada = P90 do RTT de download dos 13 clientes no treino "
             f"({float(limiar):.2f} ms).".replace(".", ",", 1), ha="center", fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.85, bottom=0.25, wspace=0.07)
    fig.savefig(DESTINO / "dispersao_download_treino.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    with BASE.open(encoding="utf-8", newline="") as arquivo:
        grupos, dias, limiar = agrupar_treino(csv.DictReader(arquivo))
    salvar_reponderacao(grupos, dias)
    salvar_tabela(grupos, limiar)
    desenhar(grupos, limiar)
