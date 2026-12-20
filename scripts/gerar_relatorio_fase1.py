"""Figuras (PDF vetorial, no tamanho final de impressão) e tabelas do Apêndice
para o relatório revisado da Fase 1 em relatorio/fase_1_v2/.

Lê o CSV íntegro (via auditar_base.preparar) e os parâmetros congelados no
treino (docs/fase_1/modelos_*_treino.json e avaliacao_teste.csv). Não refaz
nenhum ajuste: apenas desenha e tabula resultados já reproduzidos.

Uso (na raiz do projeto):
    .venv\\Scripts\\python.exe -B -W error scripts/gerar_relatorio_fase1.py
"""

import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator
import numpy as np
from scipy import stats

from auditar_base import BASE, RAIZ, preparar
from modelar_perda import N_PACOTES, converter_contagem

FASE1 = RAIZ / "docs/fase_1"
REL = RAIZ / "relatorio/fase_1_v2"
FIG = REL / "figuras"
TAB = REL / "tabelas"
CLIENTES = ("client10", "client12")
LARGURA = 6.5  # polegadas = largura útil do texto no LaTeX (16,5 cm)

# Paleta das figuras sobre fundo branco.
# Laranja e água ficam abaixo de 3:1 de contraste: por isso as famílias levam
# rótulo direto e marcador próprio (codificação secundária).
FAM_COR = {"server01-03": "#257de0", "server04-06": "#f47230", "server07": "#00b894"}
FAM_MARCA = {"server01-03": "o", "server04-06": "^", "server07": "s"}
FAM_ROTULO = {"server01-03": "server01–03", "server04-06": "server04–06", "server07": "server07"}
TXT, TXT2, GRADE = "#191919", "#666666", "#e6e6e6"
DADO, MODELO, VALE = "#9dc8f7", "#191919", "#f3f3f3"
CAIXA = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)


def familia(srv):
    if srv in ("server01", "server02", "server03"):
        return "server01-03"
    if srv in ("server04", "server05", "server06"):
        return "server04-06"
    return "server07"


def estilo():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 7.5,
        "axes.edgecolor": "#8c8c8c",
        "axes.linewidth": 0.6,
        "axes.labelcolor": TXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRADE,
        "grid.linewidth": 0.5,
        "xtick.color": TXT2,
        "ytick.color": TXT2,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "text.color": TXT,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def num(x, casas=1):
    s = f"{x:,.{casas}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def virgula(ax, eixos="xy", casas=None):
    def f(v, _):
        if casas is not None:
            return num(v, casas)
        return num(v, 0) if float(v).is_integer() else num(v, 2).rstrip("0").rstrip(",")
    if "x" in eixos:
        ax.xaxis.set_major_formatter(FuncFormatter(f))
    if "y" in eixos:
        ax.yaxis.set_major_formatter(FuncFormatter(f))


def pct(ax, eixo="y"):
    fmt = FuncFormatter(lambda v, _: f"{v * 100:.0f}%")
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(fmt)


def carregar():
    linhas = []
    with BASE.open(encoding="utf-8", newline="") as arq:
        for linha in csv.DictReader(arq):
            _, periodo, med = preparar(linha)
            linhas.append({"cli": linha["client"], "srv": linha["server"], "periodo": periodo,
                           "med": med})
    return linhas


def valores(linhas, medida, cli=None, periodo=None, srv=None):
    out = []
    for r in linhas:
        if cli and r["cli"] != cli:
            continue
        if periodo and r["periodo"] != periodo:
            continue
        if srv and r["srv"] != srv:
            continue
        v = r["med"][medida]
        if v is not None:
            out.append(float(v))
    return np.array(out)


def ecdf(v):
    x = np.sort(v)
    return x, np.arange(1, len(x) + 1) / len(x)


def salvar(fig, nome):
    fig.savefig(FIG / f"{nome}.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Figura 1 — os sete servidores formam três perfis (período completo)
# ----------------------------------------------------------------------------
def fig_perfis(linhas):
    fig, eixos = plt.subplots(1, 3, figsize=(LARGURA, 2.25))
    paineis = [("rtt_download_ms", "RTT de download (ms)", "linear"),
               ("download_mbps", "Vazão de download (Mbps)", "linear"),
               ("perda_pct", "Perda de pacotes (%)", "symlog")]
    servidores = sorted({r["srv"] for r in linhas})
    for ax, (medida, rot, escala) in zip(eixos, paineis):
        for srv in servidores:
            x, y = ecdf(valores(linhas, medida, srv=srv))
            fam = familia(srv)
            ax.step(x, y, where="post", color=FAM_COR[fam], lw=1.1, alpha=0.9)
        ax.set_xlabel(rot)
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 0.9, 1]))
        pct(ax)
        if escala == "symlog":
            ax.set_xscale("symlog", linthresh=0.01, linscale=0.6)
            ax.set_xlim(-0.002, 25)
            ax.xaxis.set_major_locator(FixedLocator([0, 0.01, 0.1, 1, 10]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(
                lambda v, _: {0: "0", 0.01: "0,01", 0.1: "0,1", 1: "1", 10: "10"}.get(round(v, 2), "")))
        else:
            virgula(ax, "x")
    eixos[0].set_ylabel("Proporção acumulada")
    eixos[0].set_title("Patamares de RTT")
    eixos[1].set_title("Vazão por servidor")
    eixos[2].set_title("Distribuição das perdas")
    # rótulos diretos (a cor nunca é o único canal)
    a = eixos[0]
    abaixo_25 = np.mean(valores(linhas, "rtt_download_ms", srv="server07") < 25)
    a.annotate(f"07 · {num(100 * abaixo_25)}% < 25 ms", (58, abaixo_25),
               xytext=(140, 0.65), fontsize=6.3, va="center",
               arrowprops=dict(arrowstyle="-", color=FAM_COR["server07"], lw=0.8))
    a.annotate("01–03 · todos < 25 ms", (11, 0.5), xytext=(140, 0.5), fontsize=6.3,
               arrowprops=dict(arrowstyle="-", color=FAM_COR["server01-03"], lw=0.8), va="center")
    a.text(140, 0.28, "04–06 · três patamares", fontsize=6.3, va="center")
    # A proporção conjunta dá o mesmo peso a cada download válido.
    vazoes = np.concatenate([valores(linhas, "download_mbps", srv=s)
                             for s in servidores if familia(s) == "server04-06"])
    ate_200 = np.mean(vazoes <= 200)
    eixos[1].annotate(f"04–06 juntos\n{num(100 * ate_200)}% dos testes\naté 200 Mbps",
                      (200, ate_200), xytext=(240, 0.66), va="center", fontsize=6.3,
                      arrowprops=dict(arrowstyle="-", color=FAM_COR["server04-06"], lw=0.8))
    handles = [plt.Line2D([], [], color=FAM_COR[f], lw=1.6) for f in FAM_COR]
    fig.legend(handles, [f"{FAM_ROTULO[f]}" for f in FAM_COR], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(w_pad=1.2)
    salvar(fig, "f1_perfis_servidores")


# ----------------------------------------------------------------------------
# Figura 2 — dispersão RTT × vazão de download no treino, cor por família
# ----------------------------------------------------------------------------
def fig_dispersao(linhas):
    fig, eixos = plt.subplots(1, 2, figsize=(LARGURA, 2.7), sharey=True)
    for ax, cli in zip(eixos, CLIENTES):
        ax.axvspan(50, 180, color=VALE, zorder=0, lw=0)
        ax.text(115, 860, "sem testes\n(50–180 ms)", ha="center", va="top", fontsize=6.5, color=TXT2)
        por_fam = defaultdict(list)
        for r in linhas:
            if r["cli"] != cli or r["periodo"] != "treino":
                continue
            x, y = r["med"]["rtt_download_ms"], r["med"]["download_mbps"]
            if x is None or y is None:
                continue
            por_fam[familia(r["srv"])].append((float(x), float(y)))
        n = sum(len(v) for v in por_fam.values())
        for fam in ("server07", "server04-06", "server01-03"):
            xs, ys = np.array(por_fam[fam]).T
            ax.scatter(xs, ys, s=11, marker=FAM_MARCA[fam], color=FAM_COR[fam], alpha=0.75,
                       edgecolors="white", linewidths=0.35, label=FAM_ROTULO[fam], zorder=3)
        # média por regime de RTT (direto no gráfico: é a mensagem)
        for lado, cond, xt in (("baixo", lambda r: r < 123.73, 300), ("alto", lambda r: r >= 123.73, 300)):
            pts = [p for v in por_fam.values() for p in v if cond(p[0])]
            m = np.mean([p[1] for p in pts])
            xm = np.mean([p[0] for p in pts])
            ax.plot([xm - 12, xm + 12] if lado == "baixo" else [xm - 25, xm + 25], [m, m],
                    color=TXT, lw=1.2, zorder=4)
            dx = 30 if lado == "baixo" else -10
            ax.text(xm + dx, m + (35 if lado == "alto" else 0),
                    f"média {num(m, 0)} Mbps\n(n = {len(pts)})", fontsize=6.5, color=TXT,
                    va="bottom" if lado == "alto" else "center",
                    ha="left" if lado == "baixo" else "center")
        ax.set_title(f"{cli}  ·  n = {n} testes de treino")
        ax.set_xlabel("RTT de download (ms)")
        ax.set_xlim(-10, 410)
        ax.set_ylim(-20, 880)
        virgula(ax)
    eixos[0].set_ylabel("Vazão de download (Mbps)")
    h, l = eixos[0].get_legend_handles_labels()
    ordem = [2, 1, 0]
    fig.legend([h[i] for i in ordem], [l[i] for i in ordem], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.06), markerscale=1.6)
    fig.tight_layout(w_pad=1.5)
    salvar(fig, "f2_dispersao_download")


# ----------------------------------------------------------------------------
# Figuras 3–5 — diagnósticos de ajuste (histograma + densidade, boxplot, QQ)
# ----------------------------------------------------------------------------
def boxplot_marginal(ax, dados, *, escala_propria=False):
    """Boxplot horizontal compacto no topo do eixo do histograma."""
    caixa = ax.inset_axes([0, 1.0, 1, 0.16], sharex=None if escala_propria else ax)
    caixa.boxplot(dados, orientation="horizontal", widths=0.6, showfliers=True, patch_artist=True,
                  boxprops=dict(facecolor="#e8f1fc", edgecolor="#4d4d4d", lw=0.6),
                  medianprops=dict(color=TXT, lw=1.1),
                  whiskerprops=dict(color="#4d4d4d", lw=0.6), capprops=dict(color="#4d4d4d", lw=0.6),
                  flierprops=dict(marker="o", ms=1.6, mfc=TXT2, mec="none", alpha=0.5))
    caixa.axis("off")
    if escala_propria:
        # A classe aberta do histograma não é uma coordenada numérica do boxplot.
        for extremo in np.unique([dados.min(), dados.max()]):
            caixa.text(extremo, 1.45, str(extremo), ha="center", va="bottom",
                       color=TXT2, fontsize=6)
    return caixa


def painel_qq(ax, dados, ppf, unidade):
    x = np.sort(dados)
    n = len(x)
    prob = (np.arange(1, n + 1) - 0.5) / n
    teor = ppf(prob)
    lo, hi = min(teor.min(), x.min()), max(teor.max(), x.max())
    ax.plot([lo, hi], [lo, hi], color=MODELO, lw=0.8, zorder=2)
    ax.scatter(teor, x, s=4, color="#257de0", alpha=0.6, lw=0, zorder=3)
    ax.set_xlabel(f"Quantil teórico ({unidade})")
    virgula(ax)
    return ax


def fig_diag_rtt(linhas, modelos):
    combos = [(c, m) for c in CLIENTES for m in ("rtt_download_ms", "rtt_upload_ms")]
    fig, eixos = plt.subplots(2, 4, figsize=(LARGURA, 3.75),
                              gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.62, wspace=0.42))
    for j, (cli, med) in enumerate(combos):
        aj = modelos["ajustes"][f"{cli}__{med}"]
        mu, sig = aj["mle"]["mu_ms"], aj["mle"]["sigma_ms"]
        d = valores(linhas, med, cli=cli, periodo="treino")
        ax = eixos[0, j]
        ax.axvspan(50, 180, color=VALE, lw=0, zorder=0)
        ax.hist(d, bins=np.arange(0, 410, 10), density=True, color="#2874bc",
                edgecolor="none")
        xx = np.linspace(-150, 400, 400)
        ax.plot(xx, stats.norm.pdf(xx, mu, sig), color=MODELO, lw=1.1)
        ax.set_xlim(-150, 400)
        ax.set_ylim(0, 0.06)
        ax.yaxis.set_major_locator(FixedLocator([0, 0.02, 0.04, 0.06]))
        # A Tabela 3 apresenta as probabilidades sem encobrir os picos.
        ax.set_xlabel("ms")
        virgula(ax, "x")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 2)))
        boxplot_marginal(ax, d)
        sentido = "download" if "download" in med else "upload"
        ax.set_title(f"{cli} · {sentido}\n", fontsize=7.5)
        q = eixos[1, j]
        painel_qq(q, d, lambda p: stats.norm.ppf(p, mu, sig), "ms")
        q.set_ylim(-30, 420)
    eixos[0, 0].set_ylabel("Densidade")
    eixos[1, 0].set_ylabel("Observado (ms)")
    salvar(fig, "f3_diagnostico_rtt")


def fig_diag_vazao(linhas, modelos):
    combos = [(c, m) for c in CLIENTES for m in ("download_mbps", "upload_mbps")]
    fig, eixos = plt.subplots(2, 4, figsize=(LARGURA, 3.75),
                              gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.62, wspace=0.42))
    for j, (cli, med) in enumerate(combos):
        aj = modelos["ajustes"][f"{cli}__{med}"]
        k, beta = aj["mle"]["k_shape"], aj["mle"]["beta_rate"]
        d = valores(linhas, med, cli=cli, periodo="treino")
        ax = eixos[0, j]
        topo = np.quantile(d, 1) * 1.6
        ax.hist(d, bins=30, range=(0, topo), density=True, color=DADO, edgecolor="white", lw=0.3)
        xx = np.linspace(topo / 600, topo, 500)
        ax.plot(xx, stats.gamma.pdf(xx, k, scale=1 / beta), color=MODELO, lw=1.1)
        ax.axvline(d.max(), color=TXT2, lw=0.7, ls=(0, (2, 2)))
        ax.text(d.max(), ax.get_ylim()[1] * 0.97, f" máx. obs.\n {num(d.max(), 0)}", fontsize=5.8,
                color=TXT2, va="top", ha="left")
        ax.set_xlim(0, topo)
        razao = aj["diagnostico_treino"]["var_modelo_mle_mbps2"] / aj["var_amostral_mbps2"]
        ax.set_xlabel("Mbps")
        virgula(ax, "x")
        ax.locator_params(axis="y", nbins=4)
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: num(1000 * v, 2).rstrip("0").rstrip(",")
        ))
        ax.tick_params(axis="y", labelsize=6, pad=1.5)
        boxplot_marginal(ax, d)
        sentido = "download" if "download" in med else "upload"
        ax.set_title(f"{cli} · {sentido}\n", fontsize=7.5)
        q = eixos[1, j]
        painel_qq(q, d, lambda p: stats.gamma.ppf(p, k, scale=1 / beta), "Mbps")
        q.text(0.04, 0.96, f"Var Gama / obs.\n= {num(razao, 2)}×", transform=q.transAxes,
               ha="left", va="top", fontsize=6.2, color=TXT)
        tq = stats.gamma.ppf(1 - 0.5 / len(d), k, scale=1 / beta)
        q.text(tq, d.max() * 1.04, "teto", ha="right", va="bottom", fontsize=6, color=TXT2)
    eixos[0, 0].set_ylabel("Densidade (10⁻³/Mbps)")
    eixos[1, 0].set_ylabel("Observado (Mbps)")
    salvar(fig, "f4_diagnostico_vazao")


def massas_perda(x, p, larg, lim):
    """Classes [j, j + larg) e uma última classe inclusiva de lim a N_PACOTES."""
    if not 0 < lim <= N_PACOTES or larg <= 0 or lim % larg:
        raise ValueError("O limite deve ser um múltiplo da largura no suporte da Binomial.")
    bordas = np.arange(0, lim + 1, larg)
    obs = np.histogram(x, bins=np.r_[bordas, N_PACOTES])[0] / len(x)
    # Diferenças de CDF perto de 1 apagariam inclusive massas de classes regulares.
    pmf = stats.binom.pmf(np.arange(lim), N_PACOTES, p)
    mod = np.r_[pmf.reshape(-1, larg).sum(axis=1), stats.binom.sf(lim - 1, N_PACOTES, p)]
    return obs, mod


def fig_diag_perda(linhas, modelos):
    fig, eixos = plt.subplots(1, 4, figsize=(LARGURA, 2.15),
                              gridspec_kw=dict(width_ratios=[1.6, 1, 1.6, 1], wspace=0.55))
    for i, cli in enumerate(CLIENTES):
        aj = modelos["ajustes"][f"{cli}__perda_pct"]
        p = aj["mle"]["p_mle"]
        brutos = [r["med"]["perda_pct"] for r in linhas
                  if r["cli"] == cli and r["periodo"] == "treino" and r["med"]["perda_pct"] is not None]
        x = np.array([converter_contagem(v) for v in brutos])
        ax = eixos[2 * i]
        if cli == "client10":
            larg, lim = 5, 120
        else:
            larg, lim = 1, 8
        obs, mod = massas_perda(x, p, larg, lim)
        # Posições de classes, com um espaço antes da cauda.
        n = len(obs) - 1
        pos = np.r_[np.arange(n), n + 1]
        ax.bar(pos, obs, width=1, color=DADO, edgecolor="none", label="observado")
        ax.stairs(mod[:-1], np.arange(n + 1) - 0.5, baseline=None, color=MODELO,
                  lw=1.0, label="Binomial (MLE)")
        ax.axvline(n, ymax=0.26, color=TXT2, ls=":", lw=0.6)
        ax.hlines(mod[-1], n + 0.5, n + 1.5, color=MODELO, lw=0.7, clip_on=False, zorder=3)
        marcas = np.arange(0, n, 8 if larg == 5 else 2)
        rotulos = [f"{j*larg}–{(j+1)*larg-1}" if larg > 1 else str(j) for j in marcas]
        ax.set_xticks([*marcas, n + 1], [*rotulos, f"≥{lim}"], fontsize=6)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, n + 1.6)
        ax.set_ylim(0, 0.8)
        pct(ax)
        ax.set_xlabel(f"perdas / {num(N_PACOTES, 0)} pacotes")
        ax.set_title(f"{cli}\n", fontsize=7.5, pad=6)
        disp = aj["diagnostico_treino"]
        zeros = 100 * stats.binom.pmf(0, N_PACOTES, p)
        zeros_txt = "<0,01%" if 0 < zeros < 0.01 else f"{num(zeros, 2)}%"
        txt = (f"zeros: obs. {num(100 * np.mean(x == 0), 0)}%\n"
               f"Binomial: {zeros_txt}\n"
               f"Var obs./Binom.: {num(disp['razao_superdispersao'], 1)}×")
        ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha="right", va="top", fontsize=5.9,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
        cauda = np.sort(x[x >= lim])
        valores_cauda = ", ".join(map(str, cauda)) if len(cauda) <= 3 else f"{cauda[0]}–{cauda[-1]}"
        detalhe = f"\n{valores_cauda} perdas" if len(cauda) else ""
        ax.text(0.98, 0.56, f"Cauda (≥{lim})\n{len(cauda)}/{len(x)} testes{detalhe}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6, color=TXT)
        boxplot_marginal(ax, x, escala_propria=True)
        q = eixos[2 * i + 1]
        quantil = stats.binom(N_PACOTES, p).ppf
        painel_qq(q, x, quantil, "contagem")
        # A referência y=x não deve estender o eixo teórico até o máximo observado.
        teto = quantil(1 - 0.5 / len(x))
        q.set_xlim(-0.06 * teto, 1.07 * teto)
        q.set_xticks([0, 10, 20, 30] if cli == "client10" else [0, 1, 2, 3, 4])
        # O detalhe usa os mesmos pares de quantis, sem recalcular após um corte.
        zoom = q.inset_axes([0.25, 0.62, 0.51, 0.33])
        painel_qq(zoom, x, quantil, "contagem")
        topo = 20 if cli == "client10" else 5
        marcas = [0, 10, 20] if cli == "client10" else [0, 2, 5]
        zoom.set(xlim=(-0.08 * topo, 1.08 * topo), ylim=(-0.08 * topo, 1.08 * topo),
                 xticks=marcas, yticks=marcas, xlabel="")
        zoom.tick_params(labelsize=5.8, pad=1, length=1.5)
        zoom.spines[:].set_visible(True)
        q.set_xlabel("Quantil Binomial")
        q.set_title(" ", fontsize=7.5)
    eixos[0].set_ylabel("Proporção dos testes")
    eixos[1].set_ylabel("Observado (contagem)")
    h, l = eixos[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.27))
    salvar(fig, "f5_diagnostico_perda")


# ----------------------------------------------------------------------------
# Figura 6 — avaliação no teste: razões preditiva/observado (escala log)
# ----------------------------------------------------------------------------
def fig_teste():
    with (FASE1 / "avaliacao_teste.csv").open(encoding="utf-8") as arq:
        linhas = list(csv.DictReader(arq))
    nomes = {"rtt_download_ms": "RTT download", "rtt_upload_ms": "RTT upload",
             "download_mbps": "Vazão download", "upload_mbps": "Vazão upload", "perda_pct": "Perda"}
    ordem = ["rtt_download_ms", "rtt_upload_ms", "download_mbps", "upload_mbps", "perda_pct"]
    linhas.sort(key=lambda r: (ordem.index(r["medida"]), r["cliente"]))
    fig, ax = plt.subplots(figsize=(LARGURA, 2.75))
    y = np.arange(len(linhas))[::-1].astype(float)
    # separa visualmente os três modelos
    for lim in (5.5, 1.5):
        ax.axhline(lim, color=GRADE, lw=0.8)
    tolerancia = 0.15
    ax.axvspan(1 - tolerancia, 1 + tolerancia, color="#e6e6e6", lw=0, zorder=0)
    ax.axvline(1, color=TXT, lw=0.8, zorder=1)
    rm = [float(r["media_pred"]) / float(r["media_obs_teste"]) for r in linhas]
    rv = [float(r["razao_var_pred_sobre_obs"]) for r in linhas]
    # Separe os símbolos sem deslocar razões quase coincidentes no eixo log.
    dy = 0.19
    for yi, a, b in zip(y, rm, rv):
        ax.plot([a, b], [yi + dy, yi - dy], color="#cfcfcf", lw=1.0, zorder=2)
    ax.scatter(rm, y + dy, s=22, marker="o", color="#257de0", zorder=3, label="média preditiva / média do teste",
               edgecolors="white", linewidths=0.6)
    ax.scatter(rv, y - dy, s=24, marker="D", color="#f47230", zorder=3,
               label="variância preditiva / variância do teste", edgecolors="white", linewidths=0.6)
    for yi, b in zip(y, rv):
        if b < 0.5 or b > 1.5:
            if b > 1:
                ax.text(b * 1.12, yi - dy, f"{num(b, 2)}×", va="center", ha="left", fontsize=6.3, color=TXT)
            else:
                ax.text(b * 1.10, yi - dy, f"{num(b, 3)}×", va="center", ha="left", fontsize=6.3,
                        color=TXT, bbox=CAIXA)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{nomes[r['medida']]} · {r['cliente']}" for r in linhas])
    ax.set_xscale("log")
    ax.set_xlim(0.009, 4)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 0.5, 1, 2]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 2).rstrip("0").rstrip(",") + "×"))
    ax.set_xlabel(f"Razão entre predição e observação (escala log)  ·  faixa cinza de ±{tolerancia:.0%}")
    ax.grid(axis="y", visible=False)
    ax.text(0.0105, 7.6, "Normal–Normal", fontsize=6.3, color=TXT2, va="center")
    ax.text(0.0105, 3.6, "Gama–Gama", fontsize=6.3, color=TXT2, va="center")
    ax.text(0.0105, 0.25, "Beta–Binomial", fontsize=6.3, color=TXT2, va="center")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    fig.tight_layout()
    salvar(fig, "f6_avaliacao_teste")


# ----------------------------------------------------------------------------
# Apêndice — uma tabela por medida: 13 clientes + 7 servidores (período completo)
# ----------------------------------------------------------------------------
def tabelas_apendice():
    medidas = [("download_mbps", "Vazão de download (Mbps)", 1),
               ("upload_mbps", "Vazão de upload (Mbps)", 1),
               ("rtt_download_ms", "RTT de download (ms)", 1),
               ("rtt_upload_ms", "RTT de upload (ms)", 1),
               ("perda_pct", "Perda de pacotes (\\%)", 3)]
    grupos = {}
    for dim in ("cliente", "servidor"):
        with (FASE1 / f"resumo_{dim}_completo.csv").open(encoding="utf-8") as arq:
            for r in csv.DictReader(arq):
                grupos[dim, r[dim], r["medida"]] = r
    blocos = []
    for med, titulo, c in medidas:
        linhas = []
        for dim, nomes in (("cliente", [f"client{i:02d}" for i in range(1, 14)]),
                           ("servidor", [f"server{i:02d}" for i in range(1, 8)])):
            if dim == "servidor":
                linhas.append("\\midrule")
            for nome in nomes:
                r = grupos[dim, nome, med]
                cel = [num(float(r["n_valido"]), 0)] + [num(float(r[k]), c) for k in
                       ("media", "mediana", "desvio_padrao_amostral", "p05", "p10", "p90", "p95", "p99")]
                var = float(r["variancia_amostral"])
                cel.insert(3, num(var, 0) if var >= 100 else num(var, 2 if var >= 1 else 4))
                rot = f"\\texttt{{{nome}}}"
                if nome in CLIENTES:
                    rot = f"\\textbf{{{rot}}}"
                    cel = [f"\\textbf{{{x}}}" for x in cel]
                linhas.append(" & ".join([rot] + cel) + " \\\\")
        blocos.append(
            "\\noindent\\begin{minipage}{\\linewidth}\\centering\n"
            f"{{\\small\\bfseries {titulo}}}\\\\[2pt]\n"
            "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrrrrrrr@{}}\n\\toprule\n"
            "Grupo & $n$ & Média & Mediana & Var. & DP & P05 & P10 & P90 & P95 & P99 \\\\\n\\midrule\n"
            + "\n".join(linhas) + "\n\\bottomrule\n\\end{tabular*}\n\\end{minipage}\n")
    (TAB / "apendice_descritivas.tex").write_text("\n\\vspace{3pt}\n".join(blocos), encoding="utf-8")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    estilo()
    linhas = carregar()
    mods = {f: json.loads((FASE1 / f"modelos_{f}_treino.json").read_text(encoding="utf-8"))
            for f in ("rtt", "vazao", "perda")}
    fig_perfis(linhas)
    fig_dispersao(linhas)
    fig_diag_rtt(linhas, mods["rtt"])
    fig_diag_vazao(linhas, mods["vazao"])
    fig_diag_perda(linhas, mods["perda"])
    fig_teste()
    tabelas_apendice()
    print("Figuras em", FIG)
    print("Tabelas em", TAB)


if __name__ == "__main__":
    main()
