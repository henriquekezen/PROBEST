"""Pesos das priors de referência e cenário ilustrativo de RTT, só com o treino."""
import csv
import json
from math import isclose

from auditar_base import RAIZ

PASTA = RAIZ / "docs/fase_1"
TAU_ILUSTRATIVO_MS = 20.0


def peso_normal(n, sigma2, tau):
    return sigma2 / (sigma2 + n * tau**2)


def decompor(familia, ajuste):
    """Centro, peso e estimativa do MESMO parâmetro da Tabela 4."""
    n, mle = ajuste["n_treino"], ajuste["mle"]
    prior, post = ajuste["prior"], ajuste["posterior"]
    if familia == "rtt":
        w = peso_normal(n, mle["sigma2_ms2"], prior["tau0_ms"])
        return "mu_ms", prior["mu0_ms"], w, mle["mu_ms"], post["mu_n_ms"]
    a, b = prior["a0"], prior["b0"]
    if familia == "vazao":
        w = b / (b + n * ajuste["media_amostral_mbps"])
        return "beta_por_mbps", a / b, w, mle["beta_rate"], post["media_beta_post"]
    if familia == "perda":
        w = (a + b) / (a + b + ajuste["n_tot"])
        return "p_fracao", a / (a + b), w, mle["p_mle"], post["media_p_post"]
    raise ValueError(f"Família desconhecida: {familia}")


def calcular(modelos):
    linhas = []
    for familia, ajustes in modelos.items():
        for chave, ajuste in sorted(ajustes.items()):
            parametro, centro, w, mle, esperado = decompor(familia, ajuste)
            media = mle + w * (centro - mle)
            if not isclose(media, esperado, rel_tol=1e-12):
                raise ValueError(f"A decomposição não reproduz a posterior de {chave}")
            linhas.append(dict(ajuste=chave, parametro=parametro, n=ajuste["n_treino"],
                               mle=mle, centro_prior=centro, peso_prior=w,
                               media_posterior=media, deslocamento=media - mle))

    # Mesmo cliente, mesmos testes, mesma variância MLE e mesmo centro nos dois cenários.
    a, b = [modelos["rtt"][f"client{i}__rtt_download_ms"] for i in (10, 12)]
    if a["prior"] != b["prior"]:
        raise ValueError("A comparação simétrica exige a mesma prior de referência")
    centro = a["prior"]["mu0_ms"]
    cenarios = []
    for nome, tau in [("referencia", a["prior"]["tau0_ms"]), ("ilustrativo", TAU_ILUSTRATIVO_MS)]:
        linha = dict(cenario=nome, centro_ms=centro, tau_ms=tau)
        for cli, ajuste in [("client10", a), ("client12", b)]:
            mle = ajuste["mle"]
            w = peso_normal(ajuste["n_treino"], mle["sigma2_ms2"], tau)
            linha[f"peso_{cli}"] = w
            linha[f"media_{cli}_ms"] = (1 - w) * mle["mu_ms"] + w * centro
        linha["delta_12_menos_10_ms"] = linha["media_client12_ms"] - linha["media_client10_ms"]
        cenarios.append(linha)
    return linhas, cenarios


def main():
    modelos = {f: json.loads((PASTA / f"modelos_{f}_treino.json").read_text(encoding="utf-8"))["ajustes"]
               for f in ("rtt", "vazao", "perda")}
    pesos, cenarios = calcular(modelos)
    for nome, dados in [("pesos_priors_treino", pesos), ("sensibilidade_priors_treino", cenarios)]:
        with (PASTA / f"{nome}.csv").open("w", encoding="utf-8", newline="") as arquivo:
            tabela = csv.DictWriter(arquivo, fieldnames=list(dados[0]), lineterminator="\n")
            tabela.writeheader()
            tabela.writerows(dados)


if __name__ == "__main__":
    main()
