"""Modelagem MLE e Bayesiana (Normal-Normal) do RTT no treino (4 ajustes).

Executa estritamente sobre periodo == 'treino' (< 23/08/2025 00h UTC).
Gera:
  - docs/fase_1/diagnostico_rtt_treino.png (histograma+Normal, boxplot, QQ plot)
  - docs/fase_1/modelos_rtt_treino.json (MLE, posterior, preditiva e diagnósticos)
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
MEDIDAS = ("rtt_download_ms", "rtt_upload_ms")
ROTULOS = {
    "rtt_download_ms": "RTT de download (ms)",
    "rtt_upload_ms": "RTT de upload (ms)",
}

# Prior difusa congelada antes de qualquer acesso ao conjunto de teste
MU_0 = 50.0
TAU_0 = 500.0
TAU_0_SQ = TAU_0 ** 2

FAIXA_VALE = (50.0, 180.0)


def ajustar_normal_conjugado(valores, mu0=MU_0, tau0_sq=TAU_0_SQ):
    x = np.asarray(valores, dtype=float)
    n = int(len(x))
    mu_mle = float(np.mean(x))
    var_mle = float(np.var(x, ddof=0))  # MLE da variância usa divisor n
    std_mle = float(np.sqrt(var_mle))
    var_amostral = float(np.var(x, ddof=1))

    # Posterior Normal-Normal com sigma^2 = var_mle fixa
    tau_n_sq = float(1.0 / (1.0 / tau0_sq + n / var_mle))
    mu_n = float(tau_n_sq * (mu0 / tau0_sq + n * mu_mle / var_mle))
    var_pred = float(var_mle + tau_n_sq)

    dist_mle = stats.norm(loc=mu_mle, scale=std_mle)
    p_vale_prev = float(dist_mle.cdf(FAIXA_VALE[1]) - dist_mle.cdf(FAIXA_VALE[0]))
    n_vale_obs = int(np.sum((x >= FAIXA_VALE[0]) & (x <= FAIXA_VALE[1])))
    p_neg_prev = float(dist_mle.cdf(0.0))

    return {
        "n_treino": n,
        "media_amostral_ms": mu_mle,
        "mediana_ms": float(np.median(x)),
        "var_amostral_ms2": var_amostral,
        "mle": {
            "mu_ms": mu_mle,
            "sigma2_ms2": var_mle,
            "sigma_ms": std_mle,
        },
        "prior": {"mu0_ms": mu0, "tau0_ms": float(np.sqrt(tau0_sq)), "tau0_sq_ms2": tau0_sq},
        "posterior": {
            "mu_n_ms": mu_n,
            "tau_n_sq_ms2": tau_n_sq,
            "tau_n_ms": float(np.sqrt(tau_n_sq)),
            "diff_bayes_menos_mle_ms": float(mu_n - mu_mle),
        },
        "preditiva": {
            "distribuicao": "Normal(mu_n, sigma2_mle + tau_n_sq)",
            "media_ms": mu_n,
            "variancia_ms2": var_pred,
            "desvio_padrao_ms": float(np.sqrt(var_pred)),
        },
        "diagnostico_treino": {
            "faixa_vale_ms": list(FAIXA_VALE),
            "n_obs_vale": n_vale_obs,
            "pct_obs_vale": float(100.0 * n_vale_obs / n),
            "pct_prev_normal_vale": float(100.0 * p_vale_prev),
            "pct_prev_normal_negativo": float(100.0 * p_neg_prev),
            "assimetria_fisher": float(stats.skew(x, bias=False)),
        },
    }


def verificar_exemplo_manual():
    # Amostra [10, 20, 30]: n=3, mu_mle=20, var_mle=200/3
    # Prior mu0=50, tau0_sq=200:
    # 1/tau_n^2 = 1/200 + 3/(200/3) = 1/200 + 9/200 = 10/200 = 1/20 => tau_n^2 = 20
    # mu_n = 20 * (50/200 + 3*20/(200/3)) = 20 * (0.25 + 0.9) = 23
    # var_pred = 200/3 + 20 = 260/3
    res = ajustar_normal_conjugado([10.0, 20.0, 30.0], mu0=50.0, tau0_sq=200.0)
    assert abs(res["mle"]["mu_ms"] - 20.0) < 1e-12
    assert abs(res["mle"]["sigma2_ms2"] - 200.0 / 3.0) < 1e-12
    assert abs(res["posterior"]["tau_n_sq_ms2"] - 20.0) < 1e-12
    assert abs(res["posterior"]["mu_n_ms"] - 23.0) < 1e-12
    assert abs(res["preditiva"]["variancia_ms2"] - 260.0 / 3.0) < 1e-12


def familia_servidor(srv):
    if srv in ("server01", "server02", "server03"):
        return "server01-03"
    if srv in ("server04", "server05", "server06"):
        return "server04-06"
    return "server07"


def carregar_treino():
    dados = defaultdict(list)
    por_familia = defaultdict(list)
    with BASE.open(encoding="utf-8", newline="") as arquivo:
        for linha in csv.DictReader(arquivo):
            _, periodo, medidas = preparar(linha)
            if periodo != "treino" or linha["client"] not in CLIENTES:
                continue
            cli, srv = linha["client"], linha["server"]
            fam = familia_servidor(srv)
            for m in MEDIDAS:
                v = medidas[m]
                if v is not None:
                    vf = float(v)
                    dados[cli, m].append(vf)
                    por_familia[cli, m, fam].append(vf)
    return dados, por_familia


def plotar_diagnosticos(dados, resultados):
    fig, eixos = plt.subplots(4, 3, figsize=(13.5, 13.5))
    linhas = [(c, m) for c in CLIENTES for m in MEDIDAS]

    for row, (cli, m) in enumerate(linhas):
        x = np.asarray(dados[cli, m], dtype=float)
        res = resultados[f"{cli}__{m}"]
        mu, sig = res["mle"]["mu_ms"], res["mle"]["sigma_ms"]
        diag = res["diagnostico_treino"]

        # Coluna 1: Histograma + densidade Normal MLE
        ax0 = eixos[row, 0]
        ax0.axvspan(FAIXA_VALE[0], FAIXA_VALE[1], color="#E0E6ED", alpha=0.5, zorder=0)
        ax0.hist(x, bins=32, density=True, color="#4C78A8", alpha=0.72, edgecolor="white", lw=0.4)
        grid = np.linspace(min(-60.0, x.min() - 20), max(x.max() + 20, mu + 2.5 * sig), 400)
        ax0.plot(grid, stats.norm.pdf(grid, mu, sig), color="#D55E00", lw=2.0,
                 label=f"Normal({mu:.1f}, {sig:.1f}²)")
        ax0.axvline(0.0, color="#333333", ls=":", lw=0.9)
        ax0.axvline(mu, color="#D55E00", ls="--", lw=1.1)
        ax0.set_title(f"{cli} · {ROTULOS[m]}", loc="left", fontsize=10.5, fontweight="bold")
        ax0.set_xlabel("ms", fontsize=9)
        ax0.set_ylabel("Densidade", fontsize=9)
        ax0.legend(fontsize=8, frameon=False, loc="upper right")
        ax0.text(0.98, 0.72,
                 f"Vale 50–180 ms:\nobs {diag['pct_obs_vale']:.1f}% vs Normal {diag['pct_prev_normal_vale']:.1f}%\n"
                 f"P(R<0) = {diag['pct_prev_normal_negativo']:.1f}%",
                 transform=ax0.transAxes, ha="right", va="top", fontsize=7.8,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.9))
        ax0.spines[["right", "top"]].set_visible(False)

        # Coluna 2: Boxplot horizontal
        ax1 = eixos[row, 1]
        ax1.boxplot(x, orientation="horizontal", widths=0.45, patch_artist=True,
                    boxprops=dict(facecolor="#A6CEE3", edgecolor="#1F4E78"),
                    medianprops=dict(color="#D55E00", lw=2.0),
                    flierprops=dict(marker="o", markersize=3, alpha=0.45, markerfacecolor="#4C78A8"))
        ax1.axvline(mu, color="#D55E00", ls="--", lw=1.2, label=f"Média {mu:.1f} ms")
        ax1.set_yticks([])
        ax1.set_xlabel("ms", fontsize=9)
        ax1.set_title(f"Boxplot (mediana = {res['mediana_ms']:.1f} ms)", loc="left", fontsize=10)
        ax1.legend(fontsize=8, frameon=False, loc="upper right")
        ax1.spines[["right", "top", "left"]].set_visible(False)

        # Coluna 3: QQ plot (quantis teóricos Normal MLE vs observados)
        ax2 = eixos[row, 2]
        n = len(x)
        probs = (np.arange(1, n + 1) - 0.5) / n
        q_teo = stats.norm.ppf(probs, loc=mu, scale=sig)
        q_obs = np.sort(x)
        ax2.scatter(q_teo, q_obs, s=12, alpha=0.65, color="#0072B2", edgecolors="none")
        lim_min = min(q_teo.min(), q_obs.min())
        lim_max = max(q_teo.max(), q_obs.max())
        ax2.plot([lim_min, lim_max], [lim_min, lim_max], color="#D55E00", ls="--", lw=1.3)
        ax2.set_title("QQ plot (Normal MLE)", loc="left", fontsize=10)
        ax2.set_xlabel("Quantis teóricos (ms)", fontsize=9)
        ax2.set_ylabel("Quantis observados (ms)", fontsize=9)
        ax2.grid(alpha=0.2)
        ax2.spines[["right", "top"]].set_visible(False)

    fig.suptitle("Diagnósticos MLE (Normal) para RTT no treino — 4 combinações",
                 x=0.04, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.96])
    fig.savefig(DESTINO / "diagnostico_rtt_treino.png", dpi=170)
    plt.close(fig)


def main():
    verificar_exemplo_manual()
    dados, por_familia = carregar_treino()

    resultados = {}
    for cli in CLIENTES:
        for m in MEDIDAS:
            chave = f"{cli}__{m}"
            resultados[chave] = ajustar_normal_conjugado(dados[cli, m])

    diag_familias = {}
    for (cli, m, fam), vals in sorted(por_familia.items()):
        x = np.asarray(vals, dtype=float)
        mu, sig = float(x.mean()), float(x.std(ddof=0))
        d = stats.norm(mu, sig)
        diag_familias[f"{cli}__{m}__{fam}"] = {
            "n": len(x),
            "mu_ms": mu,
            "sigma_ms": sig,
            "mediana_ms": float(np.median(x)),
            "pct_obs_vale_50_180": float(100.0 * np.mean((x >= 50) & (x <= 180))),
            "pct_prev_vale_50_180": float(100.0 * (d.cdf(180) - d.cdf(50))),
            "pct_prev_negativo": float(100.0 * d.cdf(0)),
        }

    plotar_diagnosticos(dados, resultados)

    saida = {
        "familia": "Normal-Normal",
        "recorte": "treino (< 2025-08-23T00:00:00+00:00)",
        "verificacao_manual_ok": True,
        "ajustes": resultados,
        "checagem_por_familia_servidor": diag_familias,
    }
    with (DESTINO / "modelos_rtt_treino.json").open("w", encoding="utf-8") as f:
        json.dump(saida, f, indent=2, ensure_ascii=False)

    print("=== RTT (Normal-Normal) no treino ===")
    for k, r in resultados.items():
        d = r["diagnostico_treino"]
        print(f"{k:28s} | n={r['n_treino']} | MLE: mu={r['mle']['mu_ms']:.4f}, sig={r['mle']['sigma_ms']:.4f} "
              f"| Bayes: mu_n={r['posterior']['mu_n_ms']:.4f} (diff={r['posterior']['diff_bayes_menos_mle_ms']:+.5f}), "
              f"pred_var={r['preditiva']['variancia_ms2']:.2f} "
              f"| Vale[50,180]: obs={d['pct_obs_vale']:.1f}% vs Normal={d['pct_prev_normal_vale']:.1f}%, P(<0)={d['pct_prev_normal_negativo']:.1f}%")
    print("\n=== Checagem diagnóstica por família de servidor (treino) ===")
    for k, d in diag_familias.items():
        print(f"{k:40s} | n={d['n']:3d} | mu={d['mu_ms']:6.2f}, sig={d['sigma_ms']:6.2f}, med={d['mediana_ms']:6.2f} "
              f"| Vale prev={d['pct_prev_vale_50_180']:5.1f}%, P(<0)={d['pct_prev_negativo']:4.1f}%")


if __name__ == "__main__":
    main()
