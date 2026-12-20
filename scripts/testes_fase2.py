"""LRTs de download da § 6. Os dois testes usam apenas a dupla no treino."""
import csv
import json
import math

from scipy.optimize import brentq
from scipy.special import digamma
from scipy.stats import chi2

from auditar_base import BASE, RAIZ, preparar

ENTRADA = RAIZ / "docs/fase_1/estatisticas_fase2.json"
SAIDA = RAIZ / "docs/fase_2/lrt_download.csv"
DUPLA = ("client10", "client12")
VAZAO = "download_mbps"
RTT = "rtt_download_ms"
ALFA = 0.05
CRITICO = float(chi2.ppf(1 - ALFA, df=1))


def separar_treino(linhas):
    """Uma observação por medida válida. A dispersão é que usa pares completos."""
    amostras = {c: {VAZAO: [], RTT: []} for c in DUPLA}
    for linha in linhas:
        cliente = linha["client"]
        if cliente not in amostras:
            continue
        _, periodo, medidas = preparar(linha)
        if periodo != "treino":
            continue
        for campo in (VAZAO, RTT):
            valor = medidas[campo]
            if valor is None:
                continue
            if campo == VAZAO and valor == 0:
                raise ValueError("Vazão zero fora do suporte da Gama. Rever o recorte.")
            amostras[cliente][campo].append(float(valor))
    return amostras


def conferir_resumos(exportacao, amostras):
    """Recalcula os campos usados nos LRTs antes de aceitar o JSON da Fase 1."""
    if (exportacao["dupla"] != list(DUPLA) or exportacao["sentido_proposto"] != "download"
            or exportacao["unidades"] != {"vazao": "Mbps", "rtt": "ms"}):
        raise ValueError("Dupla, sentido ou unidades incompatíveis com o plano.")
    treino = exportacao["periodos"]["treino"]
    for cliente, total in zip(DUPLA, (488, 470), strict=True):
        for campo in (VAZAO, RTT):
            resumo = treino[cliente][campo]
            valores = amostras[cliente][campo]
            if len(valores) != total or resumo["n"] != total:
                raise ValueError(f"Contagem inesperada em {cliente}/{campo}.")
            soma = math.fsum(valores)
            media = soma / total
            esperado = {"media": media}
            if campo == VAZAO:
                esperado.update(soma=soma, soma_log=math.fsum(map(math.log, valores)))
            else:
                esperado["soma_quadrados_desvios"] = math.fsum((r - media)**2 for r in valores)
            for chave, valor in esperado.items():
                if not math.isclose(resumo[chave], valor, rel_tol=1e-12):
                    raise ValueError(f"CSV e JSON divergem em {cliente}/{campo}/{chave}.")


def carregar_treino():
    exportacao = json.loads(ENTRADA.read_text(encoding="utf-8"))
    with BASE.open(encoding="utf-8", newline="") as arquivo:
        conferir_resumos(exportacao, separar_treino(csv.DictReader(arquivo)))
    treino = exportacao["periodos"]["treino"]
    return {c: {m: treino[c][m] for m in (VAZAO, RTT)} for c in DUPLA}


def media_conjunta(a, b):
    return (a["n"] * a["media"] + b["n"] * b["media"]) / (a["n"] + b["n"])


def resultado(medida, unidade, a, b, w, ell0, ell1, **estimativas):
    """Confere a razão das verossimilhanças antes da decisão da § 6."""
    w_log = 2 * (ell1 - ell0)
    if not (math.isfinite(w) and math.isclose(w, w_log, rel_tol=1e-11, abs_tol=1e-9)):
        raise ArithmeticError(f"{medida}: W={w} diverge de 2(ℓ1−ℓ0)={w_log}")
    if w < -1e-10:
        raise ArithmeticError(f"{medida}: W negativo")
    w = max(0.0, w)
    p = float(chi2.sf(w, df=1))
    rejeitar = w > CRITICO
    if rejeitar != (p < ALFA) and not math.isclose(p, ALFA, abs_tol=1e-14, rel_tol=0):
        raise ArithmeticError("Decisões divergentes pelo quantil e pelo p-valor")
    return dict(medida=medida, unidade=unidade, periodo="treino", sentido="download",
                cliente_A=DUPLA[0], cliente_B=DUPLA[1], n_A=a["n"], n_B=b["n"],
                media_A=a["media"], media_B=b["media"], media_conjunta=media_conjunta(a, b),
                delta_B_menos_A=b["media"] - a["media"], **estimativas,
                log_L0=ell0, log_L1=ell1, W_log=w_log, W=w, gl=1, alfa=ALFA,
                critico=CRITICO, p_valor=p, decisao="rejeitar H0" if rejeitar else "não rejeitar H0")


def forma_comum(a, b):
    """Perfila as taxas em k / média de cada grupo e zera o escore por observação."""
    d = math.fsum(g["n"] * math.log(g["media"]) - g["soma_log"]
                  for g in (a, b)) / (a["n"] + b["n"])
    if not math.isfinite(d) or d <= 0:
        raise ValueError("Forma da Gama sem máximo finito ou resumos inconsistentes")

    def escore(k):
        return math.log(k) - digamma(k) - d

    # Intervalo em torno da aproximação k ≈ 1/(2d). Brent exige troca de sinal.
    k = brentq(escore, 0.25 / d, 2 / d, xtol=1e-13)
    if abs(escore(k)) > 1e-11:
        raise ArithmeticError("Resíduo alto na estimação de k")
    return k


def lrt_gama(a, b, *, k=None):
    """§ 6.1. k explícito permite reproduzir um exemplo de forma conhecida."""
    if k is None:
        k = forma_comum(a, b)
    if not math.isfinite(k) or k <= 0:
        raise ValueError("Forma inválida")
    conjunta = media_conjunta(a, b)
    beta0 = k / conjunta
    beta_a, beta_b = k / a["media"], k / b["media"]

    def log_l(g, beta):
        return (g["n"] * (k * math.log(beta) - math.lgamma(k))
                + (k - 1) * g["soma_log"] - beta * g["soma"])

    ell0 = log_l(a, beta0) + log_l(b, beta0)
    ell1 = log_l(a, beta_a) + log_l(b, beta_b)
    w = 2 * k * math.fsum(g["n"] * math.log(conjunta / g["media"]) for g in (a, b))
    return resultado("Vazão", "Mbps", a, b, w, ell0, ell1,
                     k=k, beta_0=beta0, beta_A=beta_a, beta_B=beta_b)


def lrt_normal(a, b):
    """§ 6.2. Variância comum estimada em torno das duas médias livres."""
    n = a["n"] + b["n"]
    ss = "soma_quadrados_desvios"
    sigma2 = (a[ss] + b[ss]) / n
    if not math.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError("Variância intragrupo inválida")
    conjunta = media_conjunta(a, b)

    def log_l(g, mu):
        quadrados = g[ss] + g["n"] * (g["media"] - mu)**2
        return -0.5 * (g["n"] * math.log(2 * math.pi * sigma2) + quadrados / sigma2)

    ell0 = log_l(a, conjunta) + log_l(b, conjunta)
    ell1 = log_l(a, a["media"]) + log_l(b, b["media"])
    w = (a["n"] * b["n"] / n) * (a["media"] - b["media"])**2 / sigma2
    return resultado("RTT", "ms", a, b, w, ell0, ell1, sigma2_ms2=sigma2)


def calcular():
    treino = carregar_treino()
    a, b = (treino[c] for c in DUPLA)
    return [lrt_gama(a[VAZAO], b[VAZAO]), lrt_normal(a[RTT], b[RTT])]


def main():
    linhas = calcular()
    colunas = [
        "medida", "unidade", "periodo", "sentido", "cliente_A", "cliente_B", "n_A", "n_B",
        "media_A", "media_B", "media_conjunta", "delta_B_menos_A",
        "k", "beta_0", "beta_A", "beta_B", "sigma2_ms2",
        "log_L0", "log_L1", "W_log", "W", "gl", "alfa", "critico", "p_valor", "decisao",
    ]
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    with SAIDA.open("w", encoding="utf-8", newline="") as arquivo:
        tabela = csv.DictWriter(arquivo, fieldnames=colunas, lineterminator="\n")
        tabela.writeheader()
        tabela.writerows(linhas)
    print(f"Download, treino | {DUPLA[1]} - {DUPLA[0]} | alfa={ALFA} | crítico={CRITICO:.6f}")
    for r in linhas:
        print(f"{r['medida']} ({r['unidade']}) | diferença={r['delta_B_menos_A']:+.4f}"
              f" | W={r['W']:.8g} | p={r['p_valor']:.6g} | {r['decisao']}")


if __name__ == "__main__":
    main()
