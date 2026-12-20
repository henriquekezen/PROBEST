"""Diagnósticos descritivos de H2 e H3 nos ajustes congelados de treino."""
import csv
import json
from math import sqrt

from auditar_base import RAIZ

PASTA = RAIZ / "docs/fase_1"


def assimetrias(vazao, rtt):
    for chave, ajuste in sorted(vazao.items()):
        cli, medida = chave.split("__")
        sentido = medida.removesuffix("_mbps")
        latencia = rtt[f"{cli}__rtt_{sentido}_ms"]
        k = ajuste["mle"]["k_shape"]
        yield dict(cliente=cli, sentido=sentido, n_vazao=ajuste["n_treino"],
                   n_rtt=latencia["n_treino"], k=k,
                   vazao_fisher=ajuste["diagnostico_treino"]["assimetria_fisher"],
                   gama_teorica=2 / sqrt(k),
                   rtt_fisher=latencia["diagnostico_treino"]["assimetria_fisher"],
                   normal_teorica=0)


def efeito_arredondamento(ajuste):
    # Antes: Z = M*f é contínuo. A Binomial fornece apenas uma referência de variância.
    m = ajuste["n_pacotes_assumido"]
    antes = m**2 * ajuste["var_fracao_original"]
    depois = ajuste["var_contagem_obs"]
    p, p_arred = ajuste["media_fracao_original"], ajuste["mle"]["p_mle"]
    diag = ajuste["diagnostico_treino"]

    def dispersao(var, taxa):
        return var / (m * taxa * (1 - taxa)) if 0 < taxa < 1 else None

    return dict(n=ajuste["n_treino"], pacotes=m, zeros_originais=diag["n_zeros_reais"],
                zeros_adicionais=diag["n_positivos_arredondados_zero"],
                var_antes=antes, var_depois=depois,
                mudanca_var_pct=100 * (depois / antes - 1) if antes else None,
                dispersao_antes=dispersao(antes, p), dispersao_depois=dispersao(depois, p_arred))


def main():
    def ler(familia):
        caminho = PASTA / f"modelos_{familia}_treino.json"
        return json.loads(caminho.read_text(encoding="utf-8"))["ajustes"]

    h2 = list(assimetrias(ler("vazao"), ler("rtt")))
    h3 = [dict(cliente=chave.split("__")[0], **efeito_arredondamento(ajuste))
          for chave, ajuste in sorted(ler("perda").items())]
    for nome, dados in [("h2_assimetrias_treino", h2), ("h3_arredondamento_treino", h3)]:
        with (PASTA / f"{nome}.csv").open("w", encoding="utf-8", newline="") as arquivo:
            tabela = csv.DictWriter(arquivo, fieldnames=list(dados[0]), lineterminator="\n")
            tabela.writeheader()
            tabela.writerows(dados)


if __name__ == "__main__":
    main()
