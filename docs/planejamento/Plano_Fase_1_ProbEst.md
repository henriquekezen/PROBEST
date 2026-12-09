# ProbEst UFRJ · Plano da Fase 1

**COE241 / COS868 · 2026.2** · [Abrir o grafo interativo][grafo]

O projeto investiga como varia o desempenho de conexões de internet medidas pelo M-Lab NDT. Cada linha é um teste entre um cliente e um servidor. A vazão indica quanto se transfere por segundo, o RTT mede o tempo de ida e volta e a perda registra a porcentagem de pacotes perdidos. Como vazão e RTT são medidos no download e no upload, há **cinco variáveis de interesse**.

A Fase 1 parte de uma descrição dos 13 clientes e 7 servidores, aprofunda a análise em dois clientes e verifica até que ponto os modelos ajustados conseguem prever medições posteriores. Uma pergunta para orientar o relatório é **se dois clientes com vazões de download diferentes também diferem na latência e quanto a escolha do servidor ajuda a interpretar esse contraste**. A comparação formal por testes de hipótese pertence à Fase 2.

## Por onde começar

Abram juntos os cartões [Preparar a base][base] e [Abrir o relatório][roteiro]. Uma pessoa valida o CSV e o corte temporal. Outra abre o documento e combina onde ficarão código, tabelas e figuras. A primeira rodada termina quando outra pessoa consegue abrir a mesma base e sabe onde entregar seu resultado.

Depois, sigam as setas do grafo. Ao assumir um cartão, combinem **quem o executa, qual decisão está em aberto e o que a próxima pessoa precisa receber**. É nesse momento que vale detalhar a implementação. O progresso marcado no site fica no navegador de cada pessoa. Registrem os responsáveis e as entregas no espaço compartilhado do grupo.

## Percurso pelos 11 cartões

| Cartão | Quando começar | O que entregar |
|---|---|---|
| [Preparar a base][base] | De início | Base comum com unidades, datas em UTC, validade por medida e marca de treino/teste. Registrar as decisões de limpeza. |
| [Abrir o relatório][roteiro] | Em paralelo à base | Objetivo, pergunta, hipóteses exploratórias e estrutura do relatório. Abrir o registro de uso de IA e o local compartilhado do código. |
| [Resumir clientes][clientes] | Com a base pronta | Tabela das cinco variáveis para os 13 clientes, com diferenças comentadas. Gerar também o resumo de treino usado para escolher a dupla. |
| [Resumir servidores][servidores] | Em paralelo ao resumo por cliente | Tabela equivalente para os 7 servidores. Comentar as diferenças considerando quantas medições sustentam cada comparação. |
| [Escolher a dupla][dupla] | Assim que houver o resumo de treino por cliente | Dois clientes, justificativa numérica e recortes identificados. A escolha já libera as quatro frentes seguintes. |
| [Cruzar RTT e vazão][dispersao] | Com a dupla definida | Dispersão de download com um painel por cliente e cores por servidor. Usar pares válidos do mesmo teste e interpretar os agrupamentos. |
| [Modelar vazão][vazao] | Com a dupla definida | Quatro ajustes, um por cliente e sentido. Avaliar a Gama e declarar a convenção de taxa e escala. |
| [Modelar RTT][rtt] | Em paralelo à vazão | Quatro ajustes. Avaliar a Normal e investigar se uma única distribuição descreve os diferentes servidores atendidos pelo cliente. |
| [Modelar perda][perda] | Em paralelo às duas anteriores | Dois ajustes. Explicitar o denominador assumido para a Binomial, a conversão em contagem e o efeito do arredondamento. |
| [Discutir resultados][sintese] | Cada frente escreve ao terminar. A síntese espera todas | Responder à pergunta inicial com números e figuras. Explicar onde os modelos funcionaram, onde falharam e quais conclusões os dados sustentam. |
| [Fechar a Fase 1][entrega] | Após a síntese | Reexecutar o código a partir do CSV original e conferir o relatório pela [matriz de cobertura][cobertura]. Entregar o link funcional do código e a declaração de uso de IA. |

## Decisões que afetam mais de uma frente

**Qual arquivo e qual recorte usar?** A entrada é `ndt_tests_corrigido.csv`. Na primeira linha de dados, `download_throughput_bps` vale `82236567.99545369`. Se aparecer `8.223.656.799.545.360`, recuperem a cópia original antes de calcular qualquer estatística. Sete das 7.087 linhas têm alguma medida negativa. Preservem os outros campos válidos dessas linhas e os zeros reais de perda. O corte de **23/08/2025 às 00h UTC** dá 4.915 testes anteriores para treino e 2.172 a partir desse instante para teste, antes dos filtros por variável.

**O que pode usar a base completa?** A descrição exigida por cliente e por servidor cobre todo o período. As duas tabelas devem trazer número válido de observações, média, mediana, variância amostral, desvio padrão e quantis justificados. O P10 da vazão ajuda a caracterizar conexões lentas. O P90 ou P99 do RTT ou da perda descreve experiências ruins. Para selecionar a dupla, escolher famílias, ajustar parâmetros e decidir revisões, usem o treino. Reservem o teste para avaliar a previsão final.

**Por que considerar `client10` e `client12`?** No treino, há 488 e 470 medições, respectivamente. As vazões médias de download são 239,6 e 459,7 Mbps, enquanto os RTTs médios são próximos, 86,9 e 88,4 ms. Esse contraste justifica investigar os dois clientes. No próprio `client10`, o RTT mediano é 15,0 ms. Usem a dispersão por servidor e o QQ plot para entender por que a média representa mal parte dos testes. Confirmem a dupla com a EDA de treino e fundamentem qualquer troca nessa mesma evidência.

## O que cada frente de modelagem devolve

Usem o mesmo formato para as **dez combinações cliente–variável**. Assim, quem redigir a conclusão consegue confrontar os resultados produzidos por pessoas diferentes.

| Pergunta | Evidência esperada no relatório |
|---|---|
| Que distribuição faz sentido? | Histograma e boxplot de treino, interpretação da forma e das caudas e justificativa da família candidata. |
| Como ficou o ajuste por máxima verossimilhança (MLE)? | Parametrização, definição do estimador, valores numéricos, histograma com densidade ou massa ajustada e QQ plot. Se houver desvio importante, identificar a conclusão afetada e justificar com o treino a decisão de manter ou rever o modelo. |
| O que muda com a inferência bayesiana? | Verossimilhança, prior conjugada com hiperparâmetros justificados e posterior com equação e parâmetros atualizados. Comparar a média posterior com a MLE **do mesmo parâmetro** e interpretar o efeito da prior. |
| O modelo prevê bem novas medições? | Distribuição preditiva, equação, média e variância. Comparar ambas com a média e a variância **das observações de teste**, na mesma unidade. Explicar, por exemplo, se o modelo acertou a média, mas subestimou a dispersão. |

Na **vazão**, confiram a preditiva pelas equações (23)–(25) do enunciado. O cartão registra a ordem dos parâmetros e a escala no SciPy. No **RTT**, observem se os desvios se concentram em certos servidores ou nas caudas. Na **perda**, os 1.000 pacotes sugeridos são uma hipótese de modelagem. Uma perda positiva pequena pode virar zero no arredondamento. Conservem o percentual original para distinguir esse caso de um zero observado.

## O que precisa estar pronto no fim

- **Relatório da Fase 1.** Introdução com hipóteses iniciais, descrição dos dados, análise exploratória, modelagem e inferência, discussão e conclusão, uso de IA e link do código. As figuras devem ter unidades, e cada conclusão importante deve remeter a uma figura ou número. Considerem a repetição de testes e a composição por servidor antes de atribuir uma diferença ao cliente.
- **Material para a Fase 2.** Guardem com o código a dupla, o sentido escolhido (a proposta é download), as unidades e o recorte usado. Por cliente, preservem o tamanho da amostra, a soma das vazões e a soma de seus logaritmos. Para RTT, preservem o tamanho da amostra, a média e a soma dos quadrados dos desvios em relação à média do cliente. Isso permite estimar depois a forma comum da Gama e a variância comum do RTT para os dois testes de razão de verossimilhança.

[grafo]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/
[base]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#t-base
[roteiro]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#t-roteiro
[clientes]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#t-clientes
[servidores]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#t-servidores
[dupla]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#t-dupla
[dispersao]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#t-dispersao
[vazao]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#t-vazao
[rtt]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#t-rtt
[perda]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#t-perda
[sintese]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#t-sintese
[entrega]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#t-entrega
[cobertura]: https://probest-ufrj-plano-fase-1.henriquekezenleite.chatgpt.site/#cobertura
