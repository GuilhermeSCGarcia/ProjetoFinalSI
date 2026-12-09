import csv
import math
from typing import Dict, List, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler


# Mapeamento flexível para o campo de triagem START (aceita número ou texto)
MAPA_TRI = {
    "0": 0,
    "verde": 0,
    "vd": 0,
    "green": 0,
    "1": 1,
    "amarelo": 1,
    "am": 1,
    "yellow": 1,
    "2": 2,
    "vermelho": 2,
    "vm": 2,
    "red": 2,
    "3": 3,
    "preto": 3,
    "pr": 3,
    "black": 3,
}


def normalizar_tri(valor) -> int:
    """Converte triagem START (int, float ou string) para inteiro em {0, 1, 2, 3}."""
    if isinstance(valor, (int, np.integer)):
        return int(valor)
    if isinstance(valor, (float, np.floating)):
        return int(round(float(valor)))
    chave = str(valor).strip().lower()
    if chave in MAPA_TRI:
        return MAPA_TRI[chave]
    try:
        return int(float(chave))
    except ValueError as exc:
        raise ValueError(f"Valor de triagem ('tri') inválido: {valor!r}") from exc


def _obter_campo(row: dict, candidatos: Tuple[str, ...], obrigatorio: bool = True):
    """Busca o primeiro nome de coluna existente na linha do CSV."""
    for nome in candidatos:
        if nome in row and row[nome] is not None and str(row[nome]).strip() != "":
            return row[nome]
    if obrigatorio:
        raise KeyError(
            f"Nenhuma das colunas esperadas {candidatos} foi encontrada no CSV. "
            f"Colunas disponíveis: {list(row.keys())}"
        )
    return None


SINAIS_VITAIS_RN = ("idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim")


def carregar_vitimas_csv(map_csv_path: str) -> Dict[int, dict]:
    """
    Lê o arquivo map.csv gerado pela etapa de exploração e retorna apenas
    as células que contêm vítimas (id != -1).

    Aceita nomes de colunas padrão do VictimSim3 (x_rel, y_rel, id, idade, tri, sobr)
    e variações comuns (x, y, victim_id), além de 'tri' numérico (0..3) ou textual.
    Preserva os 10 sinais vitais (idade..queim) quando presentes para predição via RN.
    """
    vitimas: Dict[int, dict] = {}
    with open(map_csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_id = _obter_campo(row, ("id", "victim_id", "seq"), obrigatorio=False)
            if raw_id is None:
                continue
            v_id = int(float(raw_id))
            if v_id == -1:  # célula sem vítima
                continue

            x_rel = float(_obter_campo(row, ("x_rel", "x")))
            y_rel = float(_obter_campo(row, ("y_rel", "y")))
            idade = int(round(float(_obter_campo(row, ("idade", "age")))))

            raw_tri = _obter_campo(row, ("tri", "triagem", "classe"), obrigatorio=False)
            raw_sobr = _obter_campo(row, ("sobr", "sobrevivencia", "prob_sobr"), obrigatorio=False)
            tri = normalizar_tri(raw_tri) if raw_tri is not None else -1
            sobr = float(raw_sobr) if raw_sobr is not None else -1.0

            registro = {
                "id": v_id,
                "x_rel": x_rel,
                "y_rel": y_rel,
                "idade": idade,
                "tri": tri,
                "sobr": sobr,
            }
            for col in SINAIS_VITAIS_RN:
                if col == "idade":
                    continue
                if col in row and row[col] is not None and str(row[col]).strip() != "":
                    registro[col] = float(row[col])

            vitimas[v_id] = registro
    return vitimas


def carregar_vitimas_dict(victims_dict: Dict[int, dict]) -> Dict[int, dict]:
    """
    Normaliza um dicionário de vítimas vindo diretamente da memória do simulador
    (ex.: SOC_1.merge_maps) para o formato interno do pipeline.

    Espera cada entrada como:
      {v_id: {"x_rel": ..., "y_rel": ..., "idade": ..., "tri": ..., "sobr": ...}}
    (se `tri` ou `sobr` forem omitidos ou -1, mantém os sinais vitais ou `signals`
    para que o preditor RN preencha antes do clustering).
    """
    vitimas: Dict[int, dict] = {}
    for v_id, dados in victims_dict.items():
        vid = int(v_id)
        if vid == -1:
            continue

        idade_raw = dados.get("idade")
        if idade_raw is None and dados.get("signals") and len(dados["signals"]) > 1:
            idade_raw = dados["signals"][1]

        raw_tri = dados.get("tri")
        raw_sobr = dados.get("sobr")
        registro = {
            "id": vid,
            "x_rel": float(dados.get("x_rel", dados.get("x"))),
            "y_rel": float(dados.get("y_rel", dados.get("y"))),
            "idade": int(round(float(idade_raw))),
            "tri": normalizar_tri(raw_tri) if raw_tri is not None else -1,
            "sobr": float(raw_sobr) if raw_sobr is not None else -1.0,
        }
        for col in SINAIS_VITAIS_RN:
            if col != "idade" and col in dados and dados[col] is not None:
                registro[col] = float(dados[col])
        if "signals" in dados and dados["signals"] is not None:
            registro["signals"] = dados["signals"]

        vitimas[vid] = registro
    return vitimas


def distancia(x1: float, y1: float, x2: float, y2: float) -> float:
    """Distância euclidiana 2D."""
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def calcular_centroide(lista_ids: List[int], vitimas: Dict[int, dict]) -> Tuple[float, float]:
    """Calcula o centróide espacial (x_rel, y_rel) de uma lista de vítimas.
    Caso a lista esteja vazia, retorna a base (0.0, 0.0)."""
    if not lista_ids:
        return 0.0, 0.0
    soma_x = sum(vitimas[v_id]["x_rel"] for v_id in lista_ids)
    soma_y = sum(vitimas[v_id]["y_rel"] for v_id in lista_ids)
    total = len(lista_ids)
    return soma_x / total, soma_y / total


def executar_clustering(
    vitimas: Dict[int, dict],
    n_clusters: int = 5,
    seed: int = 42,
) -> Dict[int, List[int]]:
    """
    Agrupa as vítimas encontradas utilizando K-Means sobre as features
    [x_rel, y_rel, sobr * idade] normalizadas com MinMaxScaler (técnica da Tarefa 3).

    Retorna dicionário {1: [...], 2: [...], ..., n_clusters: [...]}.
    Garante funcionamento seguro mesmo quando há menos vítimas (ou pontos únicos)
    do que n_clusters (ex.: exploração na configuração Restrita).
    """
    clusters: Dict[int, List[int]] = {i: [] for i in range(1, n_clusters + 1)}
    if not vitimas:
        return clusters

    ids_ordenados = sorted(vitimas.keys())
    matriz = np.array(
        [
            [
                vitimas[v_id]["x_rel"],
                vitimas[v_id]["y_rel"],
                vitimas[v_id]["sobr"] * vitimas[v_id]["idade"],
            ]
            for v_id in ids_ordenados
        ],
        dtype=float,
    )

    n_unicos = len(np.unique(matriz, axis=0))
    k_efetivo = min(n_clusters, len(ids_ordenados), n_unicos)

    if k_efetivo <= 1:
        clusters[1] = list(ids_ordenados)
        return clusters

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(matriz)

    kmeans = KMeans(n_clusters=k_efetivo, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    for v_id, label in zip(ids_ordenados, labels):
        clusters[int(label) + 1].append(v_id)

    return clusters


def atribuir_clusters(
    clusters: Dict[int, List[int]],
    vitimas: Dict[int, dict],
) -> Dict[int, dict]:
    """
    Atribui os 5 clusters aos 5 agentes socorristas (estratégia da Tarefa 4):
      - Ordena clusters pela menor média de (sobr * idade).
      - Os 2 clusters com menor média vão para os Socorristas 1 e 2 (salvam todas as idades).
      - Os 3 clusters restantes vão para os Socorristas 3, 4 e 5 (salvam apenas idade > 12).
      - Crianças (idade <= 12) nos clusters 3, 4 e 5 são repassadas aos Socorristas 1 e 2
        priorizando a maior diferença de distância aos centróides e respeitando o
        balanceamento de carga entre Soc 1 e Soc 2.
    """
    # Calcula a média de (sobr * idade) para cada cluster; clusters vazios vão para o fim
    medias = []
    for c_id in range(1, 6):
        lista_ids = clusters.get(c_id, [])
        if lista_ids:
            media = sum(vitimas[v_id]["idade"] * vitimas[v_id]["sobr"] for v_id in lista_ids) / len(lista_ids)
        else:
            media = float("inf")
        medias.append((media, c_id))

    medias.sort()

    socorristas: Dict[int, dict] = {}

    # Socorristas 1 e 2 (salvam todas as idades)
    for i in range(2):
        num_soc = i + 1
        media_val, c_id = medias[i]
        socorristas[num_soc] = {
            "cluster_origem": c_id,
            "media_sobr_idade": 0.0 if math.isinf(media_val) else media_val,
            "ids": list(clusters.get(c_id, [])),
        }

    # Socorristas 3, 4 e 5 (salvam apenas maiores de 12 anos)
    criancas_para_repassar: List[int] = []
    for i in range(2, 5):
        num_soc = i + 1
        media_val, c_id = medias[i]

        adultos_e_jovens: List[int] = []
        for v_id in clusters.get(c_id, []):
            if vitimas[v_id]["idade"] <= 12:
                criancas_para_repassar.append(v_id)
            else:
                adultos_e_jovens.append(v_id)

        socorristas[num_soc] = {
            "cluster_origem": c_id,
            "media_sobr_idade": 0.0 if math.isinf(media_val) else media_val,
            "ids": adultos_e_jovens,
        }

    # Redistribuição das crianças para Socorristas 1 e 2 com balanceamento de carga
    if criancas_para_repassar:
        c1_x, c1_y = calcular_centroide(socorristas[1]["ids"], vitimas)
        c2_x, c2_y = calcular_centroide(socorristas[2]["ids"], vitimas)

        total_soc_1_2 = (
            len(socorristas[1]["ids"])
            + len(socorristas[2]["ids"])
            + len(criancas_para_repassar)
        )
        meta_soc1 = total_soc_1_2 // 2
        meta_soc2 = total_soc_1_2 - meta_soc1

        opcoes = []
        for v_id in criancas_para_repassar:
            vx = vitimas[v_id]["x_rel"]
            vy = vitimas[v_id]["y_rel"]
            d1 = distancia(vx, vy, c1_x, c1_y)
            d2 = distancia(vx, vy, c2_x, c2_y)
            diferenca = abs(d1 - d2)
            opcoes.append((diferenca, d1, d2, v_id))

        opcoes.sort(reverse=True)

        for _, d1, d2, v_id in opcoes:
            soc1_cheio = len(socorristas[1]["ids"]) >= meta_soc1
            soc2_cheio = len(socorristas[2]["ids"]) >= meta_soc2

            if soc1_cheio and not soc2_cheio:
                socorristas[2]["ids"].append(v_id)
            elif soc2_cheio and not soc1_cheio:
                socorristas[1]["ids"].append(v_id)
            elif d1 <= d2:
                socorristas[1]["ids"].append(v_id)
            else:
                socorristas[2]["ids"].append(v_id)

    # Validação de segurança: garante a restrição de idade dos socorristas 3, 4 e 5
    for num_soc in (3, 4, 5):
        for v_id in socorristas[num_soc]["ids"]:
            assert vitimas[v_id]["idade"] > 12, (
                f"Violação de restrição: vítima {v_id} (idade {vitimas[v_id]['idade']}) "
                f"atribuída ao Socorrista {num_soc}."
            )

    return socorristas
