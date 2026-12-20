"""Tabelas descritivas da Fase 1 e contraste exploratório da dupla no treino."""

import csv
from collections import defaultdict
from decimal import Decimal
from statistics import mean, median, variance

from auditar_base import BASE, MEDIDAS, RAIZ, preparar


def percentil(ordenados, p):
    posicao = Decimal(p) * (len(ordenados) - 1) / 100
    i = int(posicao)
    fracao = posicao - i
    if not fracao:
        return ordenados[i]
    return ordenados[i] + fracao * (ordenados[i + 1] - ordenados[i])


PERCENTIS = (5, 10, 90, 95, 99)


def estatisticas(valores):
    ordenados = sorted(valores)
    n = len(ordenados)
    var = variance(ordenados) if n > 1 else None
    qs = [percentil(ordenados, p) if n else None for p in PERCENTIS]
    return [n, mean(ordenados) if n else None, median(ordenados) if n else None,
            var, var.sqrt() if var is not None else None, *qs]


def escrever(grupos, dimensao, periodo):
    destino = RAIZ / "docs/fase_1" / f"resumo_{dimensao}_{periodo}.csv"
    with destino.open("w", encoding="utf-8", newline="") as arquivo:
        saida = csv.writer(arquivo, lineterminator="\n")
        saida.writerow(["periodo", dimensao, "medida", "n_valido", "media", "mediana",
                        "variancia_amostral", "desvio_padrao_amostral",
                        *(f"p{p:02d}" for p in PERCENTIS)])
        for grupo, medidas in sorted(grupos.items()):
            for nome, valores in medidas.items():
                saida.writerow([periodo, grupo, nome, *estatisticas(valores)])


def por_medida():
    return {nome: [] for nome in MEDIDAS}


def main():
    clientes = defaultdict(por_medida)
    servidores = defaultdict(por_medida)
    treino = defaultdict(por_medida)
    with BASE.open(encoding="utf-8", newline="") as arquivo:
        for linha in csv.DictReader(arquivo):
            _, periodo, medidas = preparar(linha)
            grupos = [clientes[linha["client"]], servidores[linha["server"]]]
            if periodo == "treino":
                grupos.append(treino[linha["client"]])
            for grupo in grupos:
                for nome, valor in medidas.items():
                    if valor is not None:
                        grupo[nome].append(valor)

    escrever(clientes, "cliente", "completo")
    escrever(treino, "cliente", "treino")
    escrever(servidores, "servidor", "completo")

    # Um limiar comum permite comparar as frequências de RTT alto.
    limiar = percentil(sorted(v for m in treino.values() for v in m["rtt_download_ms"]), 90)
    print(f"P90 do RTT de download de todo o treino: {limiar} ms")
    for cliente in ("client10", "client12"):
        valores = treino[cliente]["rtt_download_ms"]
        altos = [v for v in valores if v > limiar]
        print(f"{cliente}: {len(altos)}/{len(valores)} acima do limiar")
        if altos:
            print(f"  média acima do limiar: {mean(altos):.4f} ms")


if __name__ == "__main__":
    main()
