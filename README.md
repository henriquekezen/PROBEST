# COE241 · Vazão, latência e perda em medições de rede M-Lab NDT

Código da análise de Henrique Kezen e Eduardo Viana. Os [12 scripts](scripts/) reproduzem as duas partes do projeto, da preparação dos 7.087 testes aos testes de razão de verossimilhança para vazão e RTT de download.

## Dados de entrada

Use o **arquivo corrigido do Classroom**, `ndt_tests_corrigido.csv`, na raiz do repositório, ao lado de [requirements.txt](requirements.txt). Preserve a vírgula como separador de campos e o ponto decimal. A cópia antiga com nome duplicado tem a formatação numérica alterada e não é usada pelos scripts.

O treino inclui as medições anteriores a 23 de agosto de 2025, às 00h UTC. As demais ficam reservadas para a avaliação preditiva. A comparação entre clientes usa o treino e calcula as diferenças como `client12` menos `client10`.

## Execução

Na raiz do repositório, execute os comandos abaixo no PowerShell. A análise foi testada com Python 3.13 e as versões de NumPy, SciPy e Matplotlib indicadas em [requirements.txt](requirements.txt).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

$scripts = @(
  'scripts/auditar_base.py',
  'scripts/resumir_grupos.py',
  'scripts/dispersao_download.py',
  'scripts/ecdf_eda.py',
  'scripts/modelar_rtt.py',
  'scripts/modelar_vazao.py',
  'scripts/modelar_perda.py',
  'scripts/hipoteses_treino.py',
  'scripts/sensibilidade_priors.py',
  'scripts/avaliar_teste.py',
  'scripts/gerar_relatorio_fase1.py',
  'scripts/testes_fase2.py'
)
foreach ($s in $scripts) {
  .\.venv\Scripts\python.exe -B -W error $s
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
```

Em outros sistemas, use o Python do ambiente virtual e execute os scripts na mesma ordem.

## Resultados

| Parte do relatório | Arquivos gerados |
|---|---|
| Descrição e seleção dos clientes | `docs/fase_1/cobertura_base.csv` e `docs/fase_1/resumo_*.csv` |
| Ajustes, inferência e previsão | `docs/fase_1/modelos_*_treino.json` e `docs/fase_1/avaliacao_teste.csv` |
| Figuras 1 a 6 e apêndice | `relatorio/fase_1_v2/figuras/` e `relatorio/fase_1_v2/tabelas/` |
| Testes de hipótese, Tabela 6 | `docs/fase_2/lrt_download.csv` |
| Comparação dos pesos por servidor e por dia | `docs/fase_1/reponderacao_download_treino.csv` |

Com os 488 testes de treino de `client10` e os 470 de `client12`, as estatísticas de teste são 141,7599 para vazão e 0,0522 para RTT.
