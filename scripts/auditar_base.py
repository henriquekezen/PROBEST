"""Auditoria descritiva de cobertura da Fase 1. Execute com Python 3.11+."""

import csv
import hashlib
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
BASE = RAIZ / "ndt_tests_corrigido.csv"
TABELA = RAIZ / "docs/fase_1/cobertura_base.csv"
BASE_PREPARADA = RAIZ / "docs/fase_1/base_preparada.csv"
CORTE = datetime(2025, 8, 23, tzinfo=timezone.utc)
MEDIDAS = {
    "download_mbps": ("download_throughput_bps", Decimal("0.000001")),
    "rtt_download_ms": ("rtt_download_sec", 1000),
    "upload_mbps": ("upload_throughput_bps", Decimal("0.000001")),
    "rtt_upload_ms": ("rtt_upload_sec", 1000),
    "perda_pct": ("packet_loss_percent", 1),
}


def preparar(linha):
    instante = datetime.strptime(linha["timestamp"], "%Y-%m-%d %H:%M:%S.%f %z")
    instante = instante.astimezone(timezone.utc)
    medidas = {}
    for nome, (campo, fator) in MEDIDAS.items():
        valor = Decimal(linha[campo]) if linha[campo].strip() else None
        valido = valor is not None and valor.is_finite() and valor >= 0
        if valido and nome == "perda_pct":
            valido = valor <= 100
        medidas[nome] = valor * fator if valido else None
    return instante, "treino" if instante < CORTE else "teste", medidas


def resumir(testes):
    return {
        "testes": len(testes),
        **{nome: sum(m[nome] is not None for m in testes) for nome in MEDIDAS},
        "pares_download": sum(m["download_mbps"] is not None and
                              m["rtt_download_ms"] is not None for m in testes),
        "linhas_afetadas": sum(None in m.values() for m in testes),
        "perdas_zero": sum(m["perda_pct"] == 0 for m in testes),
    }


def main():
    with BASE.open(encoding="utf-8", newline="") as arquivo:
        linhas = list(csv.DictReader(arquivo))
    print("SHA-256", hashlib.sha256(BASE.read_bytes()).hexdigest())
    print("Primeiro download (bps)", linhas[0]["download_throughput_bps"])
    print("Duplicatas integrais", len(linhas) - len({tuple(l.values()) for l in linhas}))
    print("Campos vazios", sum(not v.strip() for l in linhas for v in l.values()))

    grupos = defaultdict(list)
    registros = []
    for numero, linha in enumerate(linhas, start=2):
        instante, periodo, medidas = preparar(linha)
        cliente, servidor = linha["client"], linha["server"]
        registro = dict(linha_origem=numero, timestamp_utc=instante.isoformat(timespec="microseconds"),
                        cliente=cliente, servidor=servidor, periodo=periodo, **medidas)
        perda = medidas["perda_pct"]
        registro["perda_fracao"] = perda / 100 if perda is not None else None
        registro.update({f"valido_{nome}": int(valor is not None) for nome, valor in medidas.items()})
        registros.append(registro)
        invalidas = {campo: linha[campo] for nome, (campo, _) in MEDIDAS.items()
                     if medidas[nome] is None}
        if invalidas:
            print(numero, instante, periodo, cliente, servidor, invalidas)
        for recorte in ("completo", periodo):
            for c, s in (("todos", "todos"), (cliente, "todos"),
                         ("todos", servidor), (cliente, servidor)):
                grupos[recorte, c, s].append(medidas)

    registros.sort(key=lambda r: r["timestamp_utc"])
    print("Intervalo UTC", registros[0]["timestamp_utc"], registros[-1]["timestamp_utc"])
    corte_utc = CORTE.isoformat(timespec="microseconds")
    print("Testes exatamente no corte", sum(r["timestamp_utc"] == corte_utc for r in registros))
    TABELA.parent.mkdir(parents=True, exist_ok=True)
    with BASE_PREPARADA.open("w", encoding="utf-8", newline="") as arquivo:
        saida = csv.DictWriter(arquivo, fieldnames=list(registros[0]), lineterminator="\n")
        saida.writeheader()
        saida.writerows(registros)
    with TABELA.open("w", encoding="utf-8", newline="") as arquivo:
        saida = csv.DictWriter(arquivo, fieldnames=["periodo", "cliente", "servidor",
                                                   *resumir([])], lineterminator="\n")
        saida.writeheader()
        for (periodo, c, s), testes in sorted(grupos.items()):
            resumo = resumir(testes)
            saida.writerow(dict(periodo=periodo, cliente=c, servidor=s, **resumo))
            if c == s == "todos":
                print(periodo, resumo)


if __name__ == "__main__":
    main()
