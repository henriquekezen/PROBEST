"""Avaliação preditiva única no conjunto de teste (>= 23/08/2025 00h UTC)
e exportação das estatísticas suficientes para a Fase 2.

Lê os parâmetros preditivos congelados no treino (modelos_*_treino.json) e
compara média e variância preditivas contra média e variância amostral (n - 1)
observadas no período de teste, nas respectivas unidades.

Gera:
  - docs/fase_1/avaliacao_teste.csv
  - docs/fase_1/avaliacao_teste.json
  - docs/fase_1/avaliacao_teste_preditiva.png
  - docs/fase_1/estatisticas_fase2.json
"""

import csv
import json
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from auditar_base import BASE, RAIZ, preparar
from modelar_perda import N_PACOTES, converter_contagem
from modelar_rtt import familia_servidor

DESTINO = RAIZ / "docs/fase_1"
CLIENTES = ("client10", "client12")
MEDIDAS_INFO = [
    ("rtt_download_ms", "ms", "ms²", "Normal-Normal"),
    ("rtt_upload_ms", "ms", "ms²", "Normal-Normal"),
    ("download_mbps", "Mbps", "Mbps²", "Gama-Gama"),
    ("upload_mbps", "Mbps", "Mbps²", "Gama-Gama"),
    ("perda_pct", "%", "%²", "Beta-Binomial"),
]


def carregar_modelos_congelados():
    modelos = {}
    for arq in ("modelos_rtt_treino.json", "modelos_vazao_treino.json", "modelos_perda_treino.json"):
        with (DESTINO / arq).open(encoding="utf-8") as f:
            conteudo = json.load(f)
            modelos.update(conteudo["ajustes"])
    return modelos


def carregar_dados_dupla():
    # Separa treino, teste e completo apenas para os clientes da dupla
    valores = defaultdict(lambda: defaultdict(list))
    perdas_dec = defaultdict(lambda: defaultdict(list))
    servidores = defaultdict(Counter)
    familias = defaultdict(Counter)

    with BASE.open(encoding="utf-8", newline="") as arquivo:
        for linha in csv.DictReader(arquivo):
            _, periodo, medidas = preparar(linha)
            cli = linha["client"]
            if cli not in CLIENTES:
                continue
            srv = linha["server"]
            fam = familia_servidor(srv)
            servidores[periodo, cli][srv] += 1
            familias[periodo, cli][fam] += 1
            for rec in (periodo, "completo"):
                for nome, val in medidas.items():
                    if val is None:
                        continue
                    valores[rec, cli][nome].append(float(val))
                    if nome == "perda_pct":
                        perdas_dec[rec, cli][nome].append(val)
    return valores, perdas_dec, servidores, familias


def resumir_teste(arr):
    x = np.asarray(arr, dtype=float)
    n = int(len(x))
    media = float(np.mean(x))
    mediana = float(np.median(x))
    var = float(np.var(x, ddof=1))  # Variância amostral (divisor n - 1)
    return n, media, mediana, var, float(np.sqrt(var))


def verificar_exemplo_manual():
    # Amostra [10, 20, 30]: n=3, media=20, var_amostral (n-1)=100, dp=10
    n, media, med, var, dp = resumir_teste([10.0, 20.0, 30.0])
    assert n == 3 and abs(media - 20.0) < 1e-12 and abs(med - 20.0) < 1e-12
    assert abs(var - 100.0) < 1e-12 and abs(dp - 10.0) < 1e-12


def extrair_preditiva(modelo, medida):
    pred = modelo["preditiva"]
    if medida.startswith("rtt"):
        return pred["media_ms"], pred["variancia_ms2"]
    if medida.endswith("mbps"):
        return pred["media_mbps"], pred["variancia_mbps2"]
    return pred["media_pct"], pred["variancia_pct2"]


def avaliar(modelos, valores, perdas_dec):
    linhas_csv = []
    detalhes = {}

    for cli in CLIENTES:
        for medida, unid, unid_var, familia in MEDIDAS_INFO:
            chave = f"{cli}__{medida}"
            mod = modelos[chave]
            n_tr = mod["n_treino"]
            media_pred, var_pred = extrair_preditiva(mod, medida)

            n_te, media_obs, med_obs, var_obs, dp_obs = resumir_teste(valores["teste", cli][medida])
            diff_media = media_pred - media_obs
            diff_media_pct = 100.0 * diff_media / media_obs if media_obs != 0 else None
            razao_var = var_pred / var_obs if var_obs > 0 else None
            diff_var_pct = 100.0 * (var_pred / var_obs - 1.0) if var_obs > 0 else None

            reg = {
                "cliente": cli,
                "medida": medida,
                "familia": familia,
                "unidade": unid,
                "unidade_var": unid_var,
                "n_treino": n_tr,
                "n_teste": n_te,
                "media_pred": media_pred,
                "media_obs_teste": media_obs,
                "mediana_obs_teste": med_obs,
                "diff_media_pred_menos_obs": diff_media,
                "diff_media_rel_pct": diff_media_pct,
                "var_pred": var_pred,
                "var_obs_teste": var_obs,
                "dp_pred": float(np.sqrt(var_pred)),
                "dp_obs_teste": dp_obs,
                "razao_var_pred_sobre_obs": razao_var,
                "diff_var_rel_pct": diff_var_pct,
            }

            if medida == "perda_pct":
                # Escala dupla: contagem arredondada x_t (n_t = 1000) e fração original
                cont_te = np.array([converter_contagem(v, N_PACOTES) for v in perdas_dec["teste", cli][medida]], dtype=float)
                _, m_x_obs, med_x_obs, v_x_obs, dp_x_obs = resumir_teste(cont_te)
                m_x_pred = mod["preditiva"]["media_contagem"]
                v_x_pred = mod["preditiva"]["variancia_contagem"]
                n_zeros_reais_te = int(sum(v == 0 for v in perdas_dec["teste", cli][medida]))
                n_zeros_x_te = int(np.sum(cont_te == 0))
                reg["escala_contagem_1000"] = {
                    "media_pred_contagem": m_x_pred,
                    "media_obs_contagem": m_x_obs,
                    "var_pred_contagem": v_x_pred,
                    "var_obs_contagem": v_x_obs,
                    "razao_var_contagem": float(v_x_pred / v_x_obs) if v_x_obs > 0 else None,
                    "n_zeros_reais_teste": n_zeros_reais_te,
                    "n_pos_viraram_zero_teste": int(n_zeros_x_te - n_zeros_reais_te),
                }
                reg["escala_fracao_original"] = {
                    "media_pred_fracao": mod["preditiva"]["media_fracao"],
                    "media_obs_fracao": float(media_obs / 100.0),
                    "var_pred_fracao": mod["preditiva"]["variancia_fracao"],
                    "var_obs_fracao": float(var_obs / 10000.0),
                }

            detalhes[chave] = reg
            linhas_csv.append({k: v for k, v in reg.items() if not isinstance(v, dict)})
    return linhas_csv, detalhes


def estatisticas_fase2(valores):
    out = {
        "dupla": list(CLIENTES),
        "sentido_proposto": "download",
        "unidades": {"vazao": "Mbps", "rtt": "ms"},
        "periodos": {},
    }
    for rec in ("treino", "teste", "completo"):
        bloco = {}
        for cli in CLIENTES:
            c_dict = {}
            for m in ("download_mbps", "upload_mbps"):
                y = np.asarray(valores[rec, cli][m], dtype=float)
                c_dict[m] = {
                    "n": int(len(y)),
                    "soma": float(np.sum(y)),
                    "soma_log": float(np.sum(np.log(y))),
                    "media": float(np.mean(y)),
                }
            for m in ("rtt_download_ms", "rtt_upload_ms"):
                r = np.asarray(valores[rec, cli][m], dtype=float)
                media_r = float(np.mean(r))
                c_dict[m] = {
                    "n": int(len(r)),
                    "media": media_r,
                    "soma_quadrados_desvios": float(np.sum((r - media_r) ** 2)),
                }
            bloco[cli] = c_dict
        out["periodos"][rec] = bloco
    return out


def plotar_comparacao(detalhes):
    fig, eixos = plt.subplots(2, 3, figsize=(13.5, 7.6))
    grupos = [
        ("RTT (ms)", ["client10__rtt_download_ms", "client10__rtt_upload_ms",
                      "client12__rtt_download_ms", "client12__rtt_upload_ms"],
         ["c10\nDL", "c10\nUL", "c12\nDL", "c12\nUL"], "ms"),
        ("Vazão (Mbps)", ["client10__download_mbps", "client10__upload_mbps",
                          "client12__download_mbps", "client12__upload_mbps"],
         ["c10\nDL", "c10\nUL", "c12\nDL", "c12\nUL"], "Mbps"),
        ("Perda de pacotes (%)", ["client10__perda_pct", "client12__perda_pct"],
         ["client10", "client12"], "%"),
    ]

    for col, (titulo, chaves, labels, unid) in enumerate(grupos):
        x = np.arange(len(chaves))
        w = 0.36

        # Linha 0: Média preditiva vs observada no teste
        ax_m = eixos[0, col]
        m_pred = [detalhes[c]["media_pred"] for c in chaves]
        m_obs = [detalhes[c]["media_obs_teste"] for c in chaves]
        ax_m.bar(x - w / 2, m_pred, w, label="Preditiva (treino)", color="#0072B2", alpha=0.88)
        ax_m.bar(x + w / 2, m_obs, w, label="Observada (teste)", color="#D55E00", alpha=0.88)
        ax_m.set_title(f"{titulo} — Média", loc="left", fontsize=10.5, fontweight="bold")
        ax_m.set_xticks(x)
        ax_m.set_xticklabels(labels, fontsize=9)
        ax_m.set_ylabel(unid, fontsize=9)
        ax_m.grid(axis="y", alpha=0.2)
        ax_m.spines[["right", "top"]].set_visible(False)

        # Linha 1: Desvio padrão preditivo vs observado no teste
        ax_s = eixos[1, col]
        s_pred = [detalhes[c]["dp_pred"] for c in chaves]
        s_obs = [detalhes[c]["dp_obs_teste"] for c in chaves]
        ax_s.bar(x - w / 2, s_pred, w, color="#0072B2", alpha=0.65)
        ax_s.bar(x + w / 2, s_obs, w, color="#D55E00", alpha=0.65)
        ax_s.set_title(f"{titulo} — Desvio padrão", loc="left", fontsize=10.5, fontweight="bold")
        ax_s.set_xticks(x)
        ax_s.set_xticklabels(labels, fontsize=9)
        ax_s.set_ylabel(unid, fontsize=9)
        ax_s.grid(axis="y", alpha=0.2)
        ax_s.spines[["right", "top"]].set_visible(False)

    handles, labels_leg = eixos[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="upper right", ncol=2, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.98, 0.97))
    fig.suptitle("Avaliação preditiva no período de teste (≥ 23/08/2025 00h UTC): nível e dispersão",
                 x=0.04, ha="left", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.91])
    fig.savefig(DESTINO / "avaliacao_teste_preditiva.png", dpi=170)
    plt.close(fig)


def main():
    verificar_exemplo_manual()
    modelos = carregar_modelos_congelados()
    valores, perdas_dec, servidores, familias = carregar_dados_dupla()
    linhas_csv, detalhes = avaliar(modelos, valores, perdas_dec)
    fase2 = estatisticas_fase2(valores)
    plotar_comparacao(detalhes)

    # Salvar CSV
    with (DESTINO / "avaliacao_teste.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas_csv[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(linhas_csv)

    # Composição por servidor e família (treino vs teste)
    comp_serv = {}
    for cli in CLIENTES:
        comp_serv[cli] = {}
        for per in ("treino", "teste"):
            tot = sum(servidores[per, cli].values())
            comp_serv[cli][per] = {
                "total": tot,
                "por_familia_pct": {
                    fam: round(100.0 * familias[per, cli][fam] / tot, 2)
                    for fam in ("server01-03", "server04-06", "server07")
                },
                "por_servidor": dict(sorted(servidores[per, cli].items())),
            }

    with (DESTINO / "avaliacao_teste.json").open("w", encoding="utf-8") as f:
        json.dump({
            "recorte_teste": ">= 2025-08-23T00:00:00+00:00",
            "verificacao_manual_ok": True,
            "avaliacao": detalhes,
            "composicao_servidores_treino_vs_teste": comp_serv,
        }, f, indent=2, ensure_ascii=False)

    with (DESTINO / "estatisticas_fase2.json").open("w", encoding="utf-8") as f:
        json.dump(fase2, f, indent=2, ensure_ascii=False)

    print("=== Avaliação preditiva no teste (10 combinações) ===")
    for k, r in detalhes.items():
        print(f"{k:26s} | n_tr={r['n_treino']} n_te={r['n_teste']} | "
              f"Media: pred={r['media_pred']:.4f} vs obs={r['media_obs_teste']:.4f} ({r['diff_media_rel_pct']:+.1f}%) | "
              f"Var: pred={r['var_pred']:.4f} vs obs={r['var_obs_teste']:.4f} (razão={r['razao_var_pred_sobre_obs']:.2f}x)")
        if "escala_contagem_1000" in r:
            ec = r["escala_contagem_1000"]
            print(f"   -> Contagem(1000): Media pred={ec['media_pred_contagem']:.2f} vs obs={ec['media_obs_contagem']:.2f} | "
                  f"Var pred={ec['var_pred_contagem']:.2f} vs obs={ec['var_obs_contagem']:.2f} (razão={ec['razao_var_contagem']:.3f}x) | "
                  f"Zeros teste: reais={ec['n_zeros_reais_teste']}, pos->0={ec['n_pos_viraram_zero_teste']}")

    print("\n=== Composição de servidores: treino vs. teste ===")
    for cli in CLIENTES:
        tr = comp_serv[cli]["treino"]
        te = comp_serv[cli]["teste"]
        print(f"{cli}: treino (n={tr['total']}) {tr['por_familia_pct']}  vs  teste (n={te['total']}) {te['por_familia_pct']}")


if __name__ == "__main__":
    main()
