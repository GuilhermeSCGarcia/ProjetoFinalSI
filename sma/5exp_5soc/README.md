# SMA de exploração: cinco exploradores e cinco socorristas

Este cenário segue a organização de `sma/1exp_1soc`: agentes baseados em `AbstAgent`, configurações individuais e decisões chamadas pelo ciclo `Env.run()`.

- `explorer.py`: DFS online em quatro direções dentro do setor ativo, setores radiais balanceados e sobreposição de 10%. A DFS atravessa células livres já conhecidas, mesmo que outro agente as tenha explorado. Dijkstra ponderado pelo custo do terreno só é usado quando o setor ativo não tem fronteiras alcançáveis e o agente abaixo da cobertura média precisa assumir outro setor. A reserva de energia para retorno à base permanece ativa.
- `map.py`: estrutura do mapa, resolução de observações sobrepostas e exportação CSV.
- `modelos/classificador.joblib` e `modelos/regressor.joblib`: calculam `tri` e `sobr` a partir dos sinais vitais da vítima durante a exportação dos mapas. O classificador/regressor fornecido usa as dez features `idade`, `fc`, `fr`, `pas`, `spo2`, `temp`, `pr`, `sg`, `fx` e `queim`.
- `victim_models.py`: carrega os modelos e adapta o estado aleatório serializado nos arquivos `.joblib` à versão NumPy do ambiente.
- `rescuer.py`: `SOC_1` espera os cinco exploradores, grava os parciais, gera o mapa consolidado e entrega o mesmo mapa e lista de vítimas a `SOC_1`…`SOC_5`.
- `main.py`: instancia ambiente, cinco socorristas e cinco exploradores.
- `config_ag_5/relaxada` e `config_ag_5/restrita`: arquivos individuais para os dez agentes, com energia 4000 e 400.

A partir da raiz de `VictSim3`, execute `python sma/5exp_5soc/main.py --profile relaxada` ou `python sma/5exp_5soc/main.py --profile restrita`.

O mestre reúne os mapas em memória e salva somente `maps/map.csv`. Os CSVs parciais não são exportados; os cinco mapas parciais e o consolidado são plotados em `maps/mapas_exploracao_<perfil>.png`. Células não observadas são omitidas. Na sobreposição, paredes prevalecem; dificuldades divergentes usam o maior custo; campos vitais não conhecidos permanecem `-1`. Para as vítimas com sinais vitais, `tri` e `sobr` vêm das previsões dos modelos.

A distribuição do mapa está implementada. `Rescuer.deliberate()` ainda é o ponto de integração para o algoritmo de atendimento às vítimas; não executa o socorro nesta etapa.





