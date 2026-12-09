import random
from typing import Dict, List, Optional, Tuple

from clustering_e_atribuicao import distancia
from custo_obstaculos import BASE_ID, precalcular_distancia_dos_pares


# Prioridade por classificação START: 0=verde, 1=amarelo, 2=vermelho, 3=preto
PESO_TRI = {
    0: 1.0,
    1: 2.0,
    2: 3.0,
    3: 0.0,
}


def criar_individuo_aleatorio(lista_ids: List[int]) -> List[int]:
    """Cria uma permutação aleatória válida dos IDs de vítimas."""
    rota = list(lista_ids)
    random.shuffle(rota)
    return rota


def calcular_distancia_rota(rota: List[int], vitimas: Dict[int, dict]) -> float:
    """Calcula distância euclidiana saindo da base (0, 0), visitando todas as vítimas e voltando à base."""
    if not rota:
        return 0.0

    x_atual = 0.0
    y_atual = 0.0
    dist_total = 0.0

    for v_id in rota:
        vx = vitimas[v_id]["x_rel"]
        vy = vitimas[v_id]["y_rel"]
        dist_total += distancia(x_atual, y_atual, vx, vy)
        x_atual = vx
        y_atual = vy

    dist_total += distancia(x_atual, y_atual, 0.0, 0.0)
    return dist_total


def calcular_custo_e_fitness(
    rota: List[int],
    vitimas: Dict[int, dict],
    peso_prioridade: float = 3.0,
    tabela_trechos: Optional[Dict[Tuple[int, int], Tuple[float, float]]] = None,
    peso_obstaculo: float = 1.0,
) -> Tuple[float, float, float]:
    """
    Calcula o custo combinado (deslocamento com penalidade de obstáculos + atraso
    no atendimento de vítimas graves e crianças):
        custo_trecho(a -> b) = d + peso_obstaculo * qtd_obst
        custo = sum(custo_trecho) + peso_prioridade * sum(w(tri_pos) * f(idade_pos) * (pos / n))
        fitness = 1000.0 / (1.0 + custo)

    Se tabela_trechos for None, usa apenas a distância euclidiana (comportamento da Tarefa 4).
    Retorna (custo, fitness, dist_total_euclidiana).
    """
    n = len(rota)
    if n == 0:
        return 0.0, 1000.0, 0.0

    if tabela_trechos is not None:
        dist_total = 0.0
        custo_deslocamento = 0.0
        atual = BASE_ID

        for v_id in rota:
            d, qtd_obst = tabela_trechos[(atual, v_id)]
            dist_total += d
            custo_deslocamento += d + peso_obstaculo * qtd_obst
            atual = v_id

        # Retorno da última vítima para a base
        d, qtd_obst = tabela_trechos[(atual, BASE_ID)]
        dist_total += d
        custo_deslocamento += d + peso_obstaculo * qtd_obst
    else:
        dist_total = calcular_distancia_rota(rota, vitimas)
        custo_deslocamento = dist_total

    penalidade_prioridade = 0.0
    for pos in range(n):
        v_id = rota[pos]
        tri = vitimas[v_id]["tri"]
        idade = vitimas[v_id]["idade"]
        peso = PESO_TRI.get(tri, 1.0)
        if idade <= 12:
            peso *= 1.3
        fator_posicao = pos / n
        penalidade_prioridade += peso * fator_posicao

    custo = custo_deslocamento + peso_prioridade * penalidade_prioridade
    fitness = 1000.0 / (1.0 + custo)
    return custo, fitness, dist_total


def contar_trechos_bloqueados(
    rota: List[int],
    tabela_trechos: Optional[Dict[Tuple[int, int], Tuple[float, float]]],
) -> int:
    """Conta quantos trechos consecutivos da rota (incluindo saída e volta à base) cruzam obstáculo."""
    if not rota or tabela_trechos is None:
        return 0

    bloqueados = 0
    atual = BASE_ID
    for v_id in rota:
        if tabela_trechos[(atual, v_id)][1] > 0.0:
            bloqueados += 1
        atual = v_id
    if tabela_trechos[(atual, BASE_ID)][1] > 0.0:
        bloqueados += 1
    return bloqueados


def selecionar_por_roleta(populacao: List[List[int]], lista_fitness: List[float]) -> List[int]:
    """Seleciona um indivíduo da população via método da roleta proporcional ao fitness."""
    soma_total = sum(lista_fitness)
    if soma_total <= 0.0:
        return random.choice(populacao)

    r = random.random()
    acumulado = 0.0
    for ind, fit in zip(populacao, lista_fitness):
        acumulado += fit / soma_total
        if acumulado >= r:
            return ind

    return populacao[-1]


def _construir_filho_pmx(pai_base: List[int], pai_miolo: List[int], i: int, j: int) -> List[int]:
    """Função auxiliar do crossover PMX: copia o miolo [i..j] de pai_miolo e preenche o resto por mapeamento."""
    n = len(pai_base)
    filho: List[int] = [-1] * n

    for pos in range(i, j + 1):
        filho[pos] = pai_miolo[pos]

    no_miolo = set(filho[i : j + 1])

    mapa = {}
    for pos in range(i, j + 1):
        mapa[pai_miolo[pos]] = pai_base[pos]

    for pos in range(n):
        if i <= pos <= j:
            continue

        candidato = pai_base[pos]
        while candidato in no_miolo:
            candidato = mapa[candidato]

        filho[pos] = candidato

    return filho


def crossover_pmx(pai1: List[int], pai2: List[int]) -> Tuple[List[int], List[int]]:
    """Crossover de mapeamento parcial (PMX) mantendo permutações válidas."""
    n = len(pai1)
    p1 = random.randint(0, n - 1)
    p2 = random.randint(0, n - 1)
    i = min(p1, p2)
    j = max(p1, p2)

    filho1 = _construir_filho_pmx(pai1, pai2, i, j)
    filho2 = _construir_filho_pmx(pai2, pai1, i, j)
    return filho1, filho2


def mudar_rota(rota: List[int]) -> List[int]:
    """Mutação híbrida (50% troca de 2 posições, 50% inversão de segmento) preservando permutação válida."""
    nova_rota = list(rota)
    n = len(nova_rota)
    if n < 2:
        return nova_rota

    p1 = random.randint(0, n - 1)
    p2 = random.randint(0, n - 1)
    while p2 == p1:
        p2 = random.randint(0, n - 1)

    i = min(p1, p2)
    j = max(p1, p2)

    if random.random() < 0.5:
        nova_rota[i], nova_rota[j] = nova_rota[j], nova_rota[i]
    else:
        nova_rota[i : j + 1] = reversed(nova_rota[i : j + 1])

    return nova_rota


def rodar_ag(
    lista_ids: List[int],
    vitimas: Dict[int, dict],
    tam_pop: int = 100,
    max_geracoes: int = 1800,
    p_cross: float = 0.8,
    p_mut: float = 0.2,
    peso_prioridade: float = 3.0,
    max_estagnacao: int = 150,
    mapa_obst: Optional[Dict[Tuple[int, int], float]] = None,
    peso_obstaculo: float = 1.0,
    piso_obstaculo: float = 10.0,
    raio_obstaculo: int = 2,
) -> dict:
    """
    Executa o Algoritmo Genético para sequenciar as vítimas atribuídas a um socorrista.
    Quando `mapa_obst` é fornecido, pré-calcula uma única vez a tabela de (distância, densidade)
    de todos os pares do cluster + base antes de iniciar as gerações.
    Trata de forma exata e segura clusters com 0, 1 ou 2 vítimas.
    """
    n = len(lista_ids)

    # Pré-cálculo único dos pares (distância, densidade de obstáculos) para este socorrista
    tabela_trechos = None
    if mapa_obst is not None and n > 0:
        tabela_trechos = precalcular_distancia_dos_pares(
            lista_ids, vitimas, mapa_obst, raio=raio_obstaculo
        )

    # Casos triviais (0 ou 1 vítima): solução ótima imediata sem rodar AG
    if n <= 1:
        rota = list(lista_ids)
        custo, fit, dist = calcular_custo_e_fitness(rota, vitimas, peso_prioridade, tabela_trechos, peso_obstaculo)
        return {
            "rota": rota,
            "custo": custo,
            "distancia": dist,
            "trechos_bloqueados": contar_trechos_bloqueados(rota, tabela_trechos),
            "fitness": fit,
            "geracoes_executadas": 0,
            "chamadas_fitness": 1 if n == 1 else 0,
            "historico_melhor_custo": [custo],
            "historico_media_custo": [custo],
        }

    # Caso com 2 vítimas: avalia diretamente as 2 permutações possíveis
    if n == 2:
        r1 = [lista_ids[0], lista_ids[1]]
        r2 = [lista_ids[1], lista_ids[0]]
        c1, f1, d1 = calcular_custo_e_fitness(r1, vitimas, peso_prioridade, tabela_trechos, peso_obstaculo)
        c2, f2, d2 = calcular_custo_e_fitness(r2, vitimas, peso_prioridade, tabela_trechos, peso_obstaculo)
        melhor = (f1, c1, d1, r1) if f1 >= f2 else (f2, c2, d2, r2)
        return {
            "rota": melhor[3],
            "custo": melhor[1],
            "distancia": melhor[2],
            "trechos_bloqueados": contar_trechos_bloqueados(melhor[3], tabela_trechos),
            "fitness": melhor[0],
            "geracoes_executadas": 1,
            "chamadas_fitness": 2,
            "historico_melhor_custo": [melhor[1]],
            "historico_media_custo": [(c1 + c2) / 2.0],
        }

    # Garante tamanho de população par para pareamento no crossover
    if tam_pop % 2 != 0:
        tam_pop += 1

    populacao = [criar_individuo_aleatorio(lista_ids) for _ in range(tam_pop)]

    avaliacoes = []
    chamadas_fitness = 0
    for ind in populacao:
        custo, fit, dist = calcular_custo_e_fitness(ind, vitimas, peso_prioridade, tabela_trechos, peso_obstaculo)
        avaliacoes.append((fit, custo, dist, ind))
        chamadas_fitness += 1

    avaliacoes.sort(reverse=True)
    melhor_fit_global = avaliacoes[0][0]
    sem_melhora = 0

    historico_melhor_custo = []
    historico_media_custo = []
    geracao = 0

    for geracao in range(max_geracoes):
        pop_atual = []
        fits_atuais = []
        soma_custos = 0.0
        for fit, custo, dist, ind in avaliacoes:
            pop_atual.append(ind)
            fits_atuais.append(fit)
            soma_custos += custo

        historico_melhor_custo.append(avaliacoes[0][1])
        historico_media_custo.append(soma_custos / tam_pop)

        # Seleção por roleta
        pais = [selecionar_por_roleta(pop_atual, fits_atuais) for _ in range(tam_pop)]

        # Cruzamento PMX por pares
        filhos = []
        for k in range(0, tam_pop, 2):
            pai1 = pais[k]
            pai2 = pais[k + 1]
            if random.random() < p_cross:
                f1, f2 = crossover_pmx(pai1, pai2)
            else:
                f1 = list(pai1)
                f2 = list(pai2)
            filhos.append(f1)
            filhos.append(f2)

        # Mutação e avaliação dos filhos
        avaliacoes_filhos = []
        for filho in filhos:
            if random.random() < p_mut:
                filho = mudar_rota(filho)
            custo, fit, dist = calcular_custo_e_fitness(filho, vitimas, peso_prioridade, tabela_trechos, peso_obstaculo)
            avaliacoes_filhos.append((fit, custo, dist, filho))
            chamadas_fitness += 1

        # Sobrevivência elitista (pais + filhos -> tam_pop melhores)
        combinados = avaliacoes + avaliacoes_filhos
        combinados.sort(reverse=True)
        avaliacoes = combinados[:tam_pop]

        # Critério de parada por estagnação
        melhor_fit_geracao = avaliacoes[0][0]
        if melhor_fit_geracao > melhor_fit_global:
            melhor_fit_global = melhor_fit_geracao
            sem_melhora = 0
        else:
            sem_melhora += 1
        if sem_melhora >= max_estagnacao:
            break

    melhor_fit, melhor_custo, melhor_dist, melhor_rota = avaliacoes[0]

    return {
        "rota": melhor_rota,
        "custo": melhor_custo,
        "distancia": melhor_dist,
        "trechos_bloqueados": contar_trechos_bloqueados(melhor_rota, tabela_trechos),
        "fitness": melhor_fit,
        "geracoes_executadas": geracao + 1,
        "chamadas_fitness": chamadas_fitness,
        "historico_melhor_custo": historico_melhor_custo,
        "historico_media_custo": historico_media_custo,
    }
