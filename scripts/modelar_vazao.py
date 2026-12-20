"""Modelagem MLE e Bayesiana (Gama-Gama) da vazão no treino (4 ajustes).

Executa estritamente sobre periodo == 'treino' (< 23/08/2025 00h UTC).
Convenções:
  - Gama(k, beta) com suporte positivo (floc=0), k = shape, beta = rate = 1/scale.
  - Prior conjugada para beta (com k fixado em k_MLE): Gamma(a0=0.01, b0=0.01).
  - Preditiva posterior: Eqs. (23)-(25) do enunciado = scipy.stats.betaprime(k, a_n, scale=b_n).
Gera:
  - docs/fase_1/diagnostico_vazao_treino.png
  - docs/fase_1/modelos_vazao_treino.json
"""

import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from auditar_base import BASE, RAIZ, preparar

DESTINO = RAIZ / "docs/fase_1"
CLIENTES = ("client10", "client12")
MEDIDAS = ("download_mbps", "upload_mbps")
ROTULOS = {
    "download_mbps": "Vazão de download (Mbps)",
    "upload_mbps": "Vazão de upload (Mbps)",
}

# Prior difusa congelada antes de qualquer acesso ao conjunto de teste
A_0 = 0.01
B_0 = 0.01


def ajustar_gama_conjugado(valores, a0=A_0, b0=B_0):
    y = np.asarray(valores, dtype=float)
    n = int(len(y))
    soma_y = float(np.sum(y))
    media_y = float(np.mean(y))
    var_amostral = float(np.var(y, ddof=1))

    k_hat, loc, scale_hat = stats.gamma.fit(y, floc=0)
    assert loc == 0.0
    k_hat = float(k_hat)
    scale_hat = float(scale_hat)
    beta_mle = float(1.0 / scale_hat)
    # Identidade da MLE da Gama: beta_mle == k_hat / media_y
    assert abs(beta_mle - k_hat / media_y) < 1e-6

    # Posterior Gama-Gama com k = k_hat fixo
    a_n = float(a0 + n * k_hat)
    b_n = float(b0 + soma_y)
    beta_bayes = float(a_n / b_n)
    var_beta_post = float(a_n / (b_n ** 2))

    # Preditiva Beta-Prime escalada: Eqs. (24) e (25)
    media_pred = float(k_hat * b_n / (a_n - 1.0))
    var_pred = float(k_hat * (k_hat + a_n - 1.0) * (b_n ** 2) / (((a_n - 1.0) ** 2) * (a_n - 2.0)))

    # Conferência independente via scipy.stats.betaprime(k, a_n, scale=b_n)
    bp = stats.betaprime(k_hat, a_n, scale=b_n)
    assert abs(float(bp.mean()) - media_pred) < 1e-9
    assert abs(float(bp.var()) - var_pred) < 1e-6

    dist_mle = stats.gamma(a=k_hat, loc=0.0, scale=scale_hat)
    var_mle_modelo = float(k_hat / (beta_mle ** 2))
    p10_obs = float(np.quantile(y, 0.10))
    pct_prev_abaixo_p10 = float(100.0 * dist_mle.cdf(p10_obs))
    pct_obs_abaixo_p10 = float(100.0 * np.mean(y <= p10_obs))

    diag = {
        "var_modelo_mle_mbps2": var_mle_modelo,
        "excesso_relativo_var_pct": float(100.0 * (var_mle_modelo / var_amostral - 1.0)),
        "p10_obs_mbps": p10_obs,
        "pct_obs_ate_p10": pct_obs_abaixo_p10,
        "pct_prev_gama_ate_p10": pct_prev_abaixo_p10,
        "assimetria_fisher": float(stats.skew(y, bias=False)),
    }

    return {
        "n_treino": n,
        "media_amostral_mbps": media_y,
        "mediana_mbps": float(np.median(y)),
        "var_amostral_mbps2": var_amostral,
        "mle": {
            "k_shape": k_hat,
            "beta_rate": beta_mle,
            "theta_scale": scale_hat,
        },
        "prior": {"a0": a0, "b0": b0},
        "posterior": {
            "a_n": a_n,
            "b_n": b_n,
            "media_beta_post": beta_bayes,
            "var_beta_post": var_beta_post,
            "diff_beta_bayes_menos_mle": float(beta_bayes - beta_mle),
            "diff_beta_relativa_pct": float(100.0 * (beta_bayes / beta_mle - 1.0)),
        },
        "preditiva": {
            "distribuicao": "BetaPrime(k, a_n, scale=b_n)",
            "media_mbps": media_pred,
            "variancia_mbps2": var_pred,
            "desvio_padrao_mbps": float(np.sqrt(var_pred)),
        },
        "diagnostico_treino": diag,
    }


def verificar_exemplo_manual():
    # Amostra [2, 6]: media=4, k_hat~3.6343; testar atualização conjugada e Eqs. (24)-(25)
    res = ajustar_gama_conjugado([2.0, 6.0], a0=1.0, b0=2.0)
    k = res["mle"]["k_shape"]
    assert abs(k - 3.6343) < 1e-3
    assert abs(res["posterior"]["a_n"] - (1.0 + 2 * k)) < 1e-12
    assert abs(res["posterior"]["b_n"] - (2.0 + 8.0)) < 1e-12


def carregar_treino():
    dados = defaultdict(list)
    with BASE.open(encoding="utf-8", newline="") as arquivo:
        for linha in csv.DictReader(arquivo):
            _, periodo, medidas = preparar(linha)
            if periodo != "treino" or linha["client"] not in CLIENTES:
                continue
            cli = linha["client"]
            for m in MEDIDAS:
                v = medidas[m]
                if v is not None:
                    dados[cli, m].append(float(v))
    return dados


def plotar_diagnosticos(dados, resultados):
    fig, eixos = plt.subplots(4, 3, figsize=(13.5, 13.5))
    linhas = [(c, m) for c in CLIENTES for m in MEDIDAS]

    for row, (cli, m) in enumerate(linhas):
        y = np.asarray(dados[cli, m], dtype=float)
        res = resultados[f"{cli}__{m}"]
        k = res["mle"]["k_shape"]
        beta = res["mle"]["beta_rate"]
        scale = res["mle"]["theta_scale"]
        diag = res["diagnostico_treino"]

        # Coluna 1: Histograma + densidade Gama MLE
        ax0 = eixos[row, 0]
        ax0.hist(y, bins=30, density=True, color="#008766", alpha=0.68, edgecolor="white", lw=0.4)
        grid = np.linspace(max(1e-3, y.min() * 0.5), y.max() * 1.15, 400)
        ax0.plot(grid, stats.gamma.pdf(grid, a=k, loc=0.0, scale=scale), color="#D55E00", lw=2.0,
                 label=f"Gama(k={k:.2f}, β={beta:.4f})")
        ax0.axvline(res["media_amostral_mbps"], color="#D55E00", ls="--", lw=1.1)
        ax0.set_title(f"{cli} · {ROTULOS[m]}", loc="left", fontsize=10.5, fontweight="bold")
        ax0.set_xlabel("Mbps", fontsize=9)
        ax0.set_ylabel("Densidade", fontsize=9)
        ax0.legend(fontsize=8, frameon=False, loc="upper right")
        extra_txt = (f"Var Gama vs obs: {diag['excesso_relativo_var_pct']:+.1f}%\n"
                     f"≤ P10 ({diag['p10_obs_mbps']:.1f}): Gama {diag['pct_prev_gama_ate_p10']:.1f}%")
        if "pct_prev_gama_vao_150_550" in diag:
            extra_txt += f"\nVão 150–550: obs {diag['pct_obs_vao_150_550']:.1f}% vs {diag['pct_prev_gama_vao_150_550']:.1f}%"
        ax0.text(0.98, 0.72, extra_txt,
                 transform=ax0.transAxes, ha="right", va="top", fontsize=7.8,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.9))
        ax0.spines[["right", "top"]].set_visible(False)

        # Coluna 2: Boxplot horizontal
        ax1 = eixos[row, 1]
        ax1.boxplot(y, orientation="horizontal", widths=0.45, patch_artist=True,
                    boxprops=dict(facecolor="#B2DF8A", edgecolor="#1B5E20"),
                    medianprops=dict(color="#D55E00", lw=2.0),
                    flierprops=dict(marker="o", markersize=3, alpha=0.45, markerfacecolor="#008766"))
        ax1.axvline(res["media_amostral_mbps"], color="#D55E00", ls="--", lw=1.2,
                    label=f"Média {res['media_amostral_mbps']:.1f} Mbps")
        ax1.set_yticks([])
        ax1.set_xlabel("Mbps", fontsize=9)
        ax1.set_title(f"Boxplot (mediana = {res['mediana_mbps']:.1f} Mbps)", loc="left", fontsize=10)
        ax1.legend(fontsize=8, frameon=False, loc="upper right")
        ax1.spines[["right", "top", "left"]].set_visible(False)

        # Coluna 3: QQ plot (quantis teóricos Gama MLE vs observados)
        ax2 = eixos[row, 2]
        n = len(y)
        probs = (np.arange(1, n + 1) - 0.5) / n
        q_teo = stats.gamma.ppf(probs, a=k, loc=0.0, scale=scale)
        q_obs = np.sort(y)
        ax2.scatter(q_teo, q_obs, s=12, alpha=0.65, color="#008766", edgecolors="none")
        lim_min = 0.0
        lim_max = max(q_teo.max(), q_obs.max())
        ax2.plot([lim_min, lim_max], [lim_min, lim_max], color="#D55E00", ls="--", lw=1.3)
        ax2.set_title("QQ plot (Gama MLE)", loc="left", fontsize=10)
        ax2.set_xlabel("Quantis teóricos (Mbps)", fontsize=9)
        ax2.set_ylabel("Quantis observados (Mbps)", fontsize=9)
        ax2.grid(alpha=0.2)
        ax2.spines[["right", "top"]].set_visible(False)

    fig.suptitle("Diagnósticos MLE (Gama, floc=0) para vazão no treino — 4 combinações",
                 x=0.04, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.96])
    fig.savefig(DESTINO / "diagnostico_vazao_treino.png", dpi=170)
    plt.close(fig)


def main():
    verificar_exemplo_manual()
    dados = carregar_treino()

    resultados = {}
    for cli in CLIENTES:
        for m in MEDIDAS:
            chave = f"{cli}__{m}"
            res = ajustar_gama_conjugado(dados[cli, m])
            if cli == "client12" and m == "download_mbps":
                y = np.asarray(dados[cli, m], dtype=float)
                dist = stats.gamma(a=res["mle"]["k_shape"], loc=0.0, scale=res["mle"]["theta_scale"])
                n_vao = int(np.sum((y >= 150.0) & (y <= 550.0)))
                res["diagnostico_treino"]["n_obs_vao_150_550"] = n_vao
                res["diagnostico_treino"]["pct_obs_vao_150_550"] = float(100.0 * n_vao / len(y))
                res["diagnostico_treino"]["pct_prev_gama_vao_150_550"] = float(
                    100.0 * (dist.cdf(550.0) - dist.cdf(150.0))
                )
            resultados[chave] = res

    plotar_diagnosticos(dados, resultados)

    saida = {
        "familia": "Gama-Gama",
        "recorte": "treino (< 2025-08-23T00:00:00+00:00)",
        "verificacao_manual_ok": True,
        "ajustes": resultados,
    }
    with (DESTINO / "modelos_vazao_treino.json").open("w", encoding="utf-8") as f:
        json.dump(saida, f, indent=2, ensure_ascii=False)

    print("=== Vazão (Gama-Gama, floc=0) no treino ===")
    for k, r in resultados.items():
        d = r["diagnostico_treino"]
        extra = ""
        if "pct_prev_gama_vao_150_550" in d:
            extra = f" | Vão[150,550]: obs={d['pct_obs_vao_150_550']:.1f}% vs Gama={d['pct_prev_gama_vao_150_550']:.1f}%"
        print(f"{k:26s} | n={r['n_treino']} | MLE: k={r['mle']['k_shape']:.4f}, beta={r['mle']['beta_rate']:.6f} "
              f"| Bayes: beta={r['posterior']['media_beta_post']:.6f} ({r['posterior']['diff_beta_relativa_pct']:+.4f}%) "
              f"| Pred: media={r['preditiva']['media_mbps']:.2f}, var={r['preditiva']['variancia_mbps2']:.1f} "
              f"| VarGama vs obs={d['excesso_relativo_var_pct']:+.1f}%, <=P10: Gama={d['pct_prev_gama_ate_p10']:.1f}%{extra}")


if __name__ == "__main__":
    main()
