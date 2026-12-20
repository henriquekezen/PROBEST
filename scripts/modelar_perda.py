"""Modelagem MLE e Bayesiana (Beta-Binomial) da perda de pacotes no treino (2 ajustes).

Executa estritamente sobre periodo == 'treino' (< 23/08/2025 00h UTC).
Convenções:
  - n_t = 1.000 pacotes assumidos por teste (sugestão § 4.2 do enunciado).
  - Conversão: fracao = perda_pct / 100; contagem x_t = round_half_up(n_t * fracao).
  - Prior conjugada congelada: p ~ Beta(a0=1, b0=1) (Uniforme em [0, 1]).
  - Preditiva em fração (X_novo / n_star): média dividida por n_star e variância por n_star^2.
Gera:
  - docs/fase_1/diagnostico_perda_treino.png
  - docs/fase_1/modelos_perda_treino.json
"""

import csv
import json
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from auditar_base import BASE, RAIZ, preparar

DESTINO = RAIZ / "docs/fase_1"
CLIENTES = ("client10", "client12")
N_PACOTES = 1000
A_0 = 1.0
B_0 = 1.0


def converter_contagem(perda_pct_decimal, n_pacotes=N_PACOTES):
    # fracao = perda_pct / 100 => n_pacotes * fracao = (n_pacotes / 100) * perda_pct
    fator = Decimal(n_pacotes) / Decimal(100)
    return int((perda_pct_decimal * fator).to_integral_value(rounding=ROUND_HALF_UP))


def ajustar_beta_binomial(perdas_pct_decimal, n_pacotes=N_PACOTES, a0=A_0, b0=B_0):
    n = len(perdas_pct_decimal)
    fracoes = np.array([float(v / Decimal(100)) for v in perdas_pct_decimal], dtype=float)
    contagens = np.array([converter_contagem(v, n_pacotes) for v in perdas_pct_decimal], dtype=int)

    x_tot = int(np.sum(contagens))
    n_tot = int(n * n_pacotes)
    p_mle = float(x_tot / n_tot)

    # Posterior Beta(a_n, b_n)
    a_n = float(a0 + x_tot)
    b_n = float(b0 + (n_tot - x_tot))
    p_bayes = float(a_n / (a_n + b_n))

    # Preditiva Beta-Binomial para novo teste com n_star = n_pacotes
    n_star = n_pacotes
    media_x_pred = float(n_star * a_n / (a_n + b_n))
    var_x_pred = float(
        n_star * a_n * b_n * (a_n + b_n + n_star) / (((a_n + b_n) ** 2) * (a_n + b_n + 1.0))
    )

    # Conferência independente via scipy.stats.betabinom
    bb = stats.betabinom(n_star, a_n, b_n)
    assert abs(float(bb.mean()) - media_x_pred) < 1e-9
    assert abs(float(bb.var()) - var_x_pred) < 1e-9

    # Conversão para fração (X_novo / n_star) e percentual
    media_frac_pred = float(media_x_pred / n_star)
    var_frac_pred = float(var_x_pred / (n_star ** 2))
    media_pct_pred = float(media_frac_pred * 100.0)
    var_pct_pred = float(var_frac_pred * (100.0 ** 2))

    # Diagnósticos de arredondamento e superdispersão
    n_zeros_reais = int(sum(v == 0 for v in perdas_pct_decimal))
    n_zeros_contagem = int(np.sum(contagens == 0))
    n_pos_viraram_zero = int(n_zeros_contagem - n_zeros_reais)

    var_x_obs = float(np.var(contagens, ddof=1))
    var_x_binom = float(n_pacotes * p_mle * (1.0 - p_mle))
    razao_dispersao = float(var_x_obs / var_x_binom) if var_x_binom > 0 else None

    return {
        "n_treino": n,
        "n_pacotes_assumido": n_pacotes,
        "x_tot": x_tot,
        "n_tot": n_tot,
        "media_fracao_original": float(np.mean(fracoes)),
        "var_fracao_original": float(np.var(fracoes, ddof=1)),
        "media_contagem_obs": float(np.mean(contagens)),
        "var_contagem_obs": var_x_obs,
        "mle": {
            "p_mle": p_mle,
            "p_mle_pct": float(100.0 * p_mle),
        },
        "prior": {"a0": a0, "b0": b0},
        "posterior": {
            "a_n": a_n,
            "b_n": b_n,
            "media_p_post": p_bayes,
            "media_p_post_pct": float(100.0 * p_bayes),
            "diff_p_bayes_menos_mle": float(p_bayes - p_mle),
        },
        "preditiva": {
            "distribuicao": f"BetaBinomial(n_star={n_star}, a_n, b_n)",
            "media_contagem": media_x_pred,
            "variancia_contagem": var_x_pred,
            "media_fracao": media_frac_pred,
            "variancia_fracao": var_frac_pred,
            "media_pct": media_pct_pred,
            "variancia_pct2": var_pct_pred,
        },
        "diagnostico_treino": {
            "n_zeros_reais": n_zeros_reais,
            "n_positivos_arredondados_zero": n_pos_viraram_zero,
            "n_zeros_em_contagem": n_zeros_contagem,
            "pct_positivos_viraram_zero": float(100.0 * n_pos_viraram_zero / n),
            "var_binom_teorica_contagem": var_x_binom,
            "razao_superdispersao": razao_dispersao,
            "prob_zero_binom_pct": float(100.0 * stats.binom.pmf(0, n_pacotes, p_mle)),
            "pct_obs_zero_contagem": float(100.0 * n_zeros_contagem / n),
        },
    }, contagens


def verificar_exemplo_manual():
    # 2 testes com n_t=1000: perda 0.04% -> x=0 (arredondado!), perda 0.10% -> x=1
    # x_tot=1, n_tot=2000 => p_mle = 1/2000 = 0.0005
    # Prior Beta(1,1) => a_n=2, b_n=2000 => p_bayes = 2/2002
    res, x = ajustar_beta_binomial([Decimal("0.04"), Decimal("0.10")], n_pacotes=1000, a0=1.0, b0=1.0)
    assert list(x) == [0, 1]
    assert res["diagnostico_treino"]["n_zeros_reais"] == 0
    assert res["diagnostico_treino"]["n_positivos_arredondados_zero"] == 1
    assert abs(res["mle"]["p_mle"] - 1.0 / 2000.0) < 1e-12
    assert abs(res["posterior"]["media_p_post"] - 2.0 / 2002.0) < 1e-12


def carregar_treino():
    perdas = defaultdict(list)
    outliers_c12 = []
    with BASE.open(encoding="utf-8", newline="") as arquivo:
        for num_linha, linha in enumerate(csv.DictReader(arquivo), start=2):
            instante, periodo, medidas = preparar(linha)
            if periodo != "treino" or linha["client"] not in CLIENTES:
                continue
            cli = linha["client"]
            p = medidas["perda_pct"]
            if p is not None:
                perdas[cli].append(p)
                if cli == "client12" and p > Decimal("1.0"):
                    outliers_c12.append({
                        "linha_origem": num_linha,
                        "timestamp_utc": instante.isoformat(),
                        "servidor": linha["server"],
                        "perda_pct": float(p),
                        "contagem_1000": converter_contagem(p),
                        "download_mbps": float(medidas["download_mbps"]) if medidas["download_mbps"] is not None else None,
                        "rtt_download_ms": float(medidas["rtt_download_ms"]) if medidas["rtt_download_ms"] is not None else None,
                    })
    return perdas, outliers_c12


def plotar_diagnosticos(contagens_por_cli, resultados):
    fig, eixos = plt.subplots(2, 3, figsize=(13.5, 7.6))

    for row, cli in enumerate(CLIENTES):
        x = contagens_por_cli[cli]
        res = resultados[f"{cli}__perda_pct"]
        p_mle = res["mle"]["p_mle"]
        diag = res["diagnostico_treino"]

        # Coluna 1: Histograma das contagens + PMF Binomial MLE
        ax0 = eixos[row, 0]
        x_max_plot = max(int(np.quantile(x, 0.995)) + 5, int(N_PACOTES * p_mle * 3) + 10)
        bins = np.arange(-0.5, x_max_plot + 1.5, max(1, x_max_plot // 35))
        ax0.hist(x[x <= x_max_plot], bins=bins, density=True, color="#8A4C91", alpha=0.70,
                 edgecolor="white", lw=0.4, label="Contagens observadas (x_t)")
        ks = np.arange(0, x_max_plot + 1)
        ax0.plot(ks, stats.binom.pmf(ks, N_PACOTES, p_mle), color="#D55E00", lw=2.0,
                 label=f"Binomial(1000, {p_mle:.5f})")
        ax0.set_title(f"{cli} · Perda em contagem (n_t = 1000)", loc="left", fontsize=10.5, fontweight="bold")
        ax0.set_xlabel("Pacotes perdidos estimados por teste (x_t)", fontsize=9)
        ax0.set_ylabel("Massa / Densidade", fontsize=9)
        ax0.legend(fontsize=8, frameon=False, loc="upper right")
        ax0.text(0.98, 0.72,
                 f"Zeros reais: {diag['n_zeros_reais']} | Pos→0: {diag['n_positivos_arredondados_zero']}\n"
                 f"P(X=0): obs {diag['pct_obs_zero_contagem']:.1f}% vs Binom {diag['prob_zero_binom_pct']:.1f}%\n"
                 f"Razão de dispersão: {diag['razao_superdispersao']:.1f}×",
                 transform=ax0.transAxes, ha="right", va="top", fontsize=7.8,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.9))
        ax0.spines[["right", "top"]].set_visible(False)

        # Coluna 2: Boxplot horizontal das contagens
        ax1 = eixos[row, 1]
        ax1.boxplot(x, orientation="horizontal", widths=0.45, patch_artist=True,
                    boxprops=dict(facecolor="#DECBE4", edgecolor="#542788"),
                    medianprops=dict(color="#D55E00", lw=2.0),
                    flierprops=dict(marker="o", markersize=3, alpha=0.5, markerfacecolor="#8A4C91"))
        ax1.axvline(res["media_contagem_obs"], color="#D55E00", ls="--", lw=1.2,
                    label=f"Média {res['media_contagem_obs']:.2f} pcts")
        ax1.set_yticks([])
        ax1.set_xlabel("Pacotes perdidos por teste (x_t, escala completa)", fontsize=9)
        ax1.set_title(f"Boxplot (máx = {int(x.max())} pcts)", loc="left", fontsize=10)
        ax1.legend(fontsize=8, frameon=False, loc="upper right")
        ax1.spines[["right", "top", "left"]].set_visible(False)

        # Coluna 3: QQ plot (quantis teóricos Binomial MLE vs contagens observadas)
        ax2 = eixos[row, 2]
        n = len(x)
        probs = (np.arange(1, n + 1) - 0.5) / n
        q_teo = stats.binom.ppf(probs, N_PACOTES, p_mle)
        q_obs = np.sort(x)
        ax2.scatter(q_teo, q_obs, s=14, alpha=0.65, color="#8A4C91", edgecolors="none")
        lim_max = max(float(q_teo.max()), float(q_obs.max()))
        ax2.plot([0, lim_max], [0, lim_max], color="#D55E00", ls="--", lw=1.3)
        ax2.set_title("QQ plot (Binomial MLE)", loc="left", fontsize=10)
        ax2.set_xlabel("Quantis teóricos Binomial (x_t)", fontsize=9)
        ax2.set_ylabel("Quantis observados (x_t)", fontsize=9)
        ax2.grid(alpha=0.2)
        ax2.spines[["right", "top"]].set_visible(False)

    fig.suptitle("Diagnósticos MLE (Binomial, n_t = 1000) para perda de pacotes no treino",
                 x=0.04, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    fig.savefig(DESTINO / "diagnostico_perda_treino.png", dpi=170)
    plt.close(fig)


def main():
    verificar_exemplo_manual()
    perdas, outliers_c12 = carregar_treino()

    resultados = {}
    contagens_por_cli = {}
    for cli in CLIENTES:
        res, x = ajustar_beta_binomial(perdas[cli])
        resultados[f"{cli}__perda_pct"] = res
        contagens_por_cli[cli] = x

    plotar_diagnosticos(contagens_por_cli, resultados)

    saida = {
        "familia": "Beta-Binomial",
        "recorte": "treino (< 2025-08-23T00:00:00+00:00)",
        "n_pacotes_assumido": N_PACOTES,
        "regra_arredondamento": "ROUND_HALF_UP sobre 1000 * (perda_pct / 100)",
        "verificacao_manual_ok": True,
        "ajustes": resultados,
        "outliers_client12_acima_1pct": outliers_c12,
    }
    with (DESTINO / "modelos_perda_treino.json").open("w", encoding="utf-8") as f:
        json.dump(saida, f, indent=2, ensure_ascii=False)

    print("=== Perda de pacotes (Beta-Binomial, n_t=1000) no treino ===")
    for k, r in resultados.items():
        d = r["diagnostico_treino"]
        print(f"{k:22s} | n={r['n_treino']} | x_tot={r['x_tot']}/{r['n_tot']} "
              f"| MLE p={r['mle']['p_mle']:.6f} ({r['mle']['p_mle_pct']:.4f}%) "
              f"| Bayes p={r['posterior']['media_p_post']:.6f} "
              f"| Pred(pct): media={r['preditiva']['media_pct']:.4f}%, var={r['preditiva']['variancia_pct2']:.6f} "
              f"| Zeros reais={d['n_zeros_reais']}, Pos->0={d['n_positivos_arredondados_zero']} "
              f"| Superdispersão={d['razao_superdispersao']:.2f}x")
    print("\n=== Outliers client12 (perda > 1% no treino) ===")
    for o in outliers_c12:
        print(f"  linha={o['linha_origem']} | {o['timestamp_utc']} | {o['servidor']} "
              f"| perda={o['perda_pct']:.4f}% (x_t={o['contagem_1000']}) "
              f"| DL={o['download_mbps']:.1f} Mbps | RTT_DL={o['rtt_download_ms']:.1f} ms")


if __name__ == "__main__":
    main()
