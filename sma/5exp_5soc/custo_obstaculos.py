import csv
from typing import Dict, Tuple


from clustering_e_atribuicao import distancia


OBST_WALL = 100.0
BASE_ID = -1


def _obter_coluna(row: dict, candidatos: Tuple[str, ...]):
    """Retorna o primeiro campo encontrado na linha do CSV dentre os nomes candidatos."""
    for nome in candidatos:
        if nome in row and row[nome] is not None and str(row[nome]).strip() != "":
            return row[nome]
    raise KeyError(
        f"Nenhuma das colunas esperadas {candidatos} foi encontrada no CSV. "
        f"Colunas disponíveis: {list(row.keys())}"
    )


def carregar_mapa_obstaculos_csv(map_csv_path: str) -> Dict[Tuple[int, int], float]:
    """
    Lê todas as células presentes no map.csv da exploração e devolve um dicionário
    {(x_rel, y_rel): obst} com coordenadas inteiras.
    """
    mapa_obst: Dict[Tuple[int, int], float] = {}
    with open(map_csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            x = int(round(float(_obter_coluna(row, ("x_rel", "x")))))
            y = int(round(float(_obter_coluna(row, ("y_rel", "y")))))
            obst = float(_obter_coluna(row, ("obst", "difficulty", "obstaculo")))
            mapa_obst[(x, y)] = obst
    return mapa_obst


def carregar_mapa_obstaculos_sim(sim_map, base: Tuple[int, int] = (0, 0)) -> Dict[Tuple[int, int], float]:
    """
    Converte o objeto Map do VictimSim3 para o formato padrão {(x_rel, y_rel): obst}.
    Aceita tanto células em tupla `(difficulty, victim_seq, actions_res)` quanto
    em dicionário `{"obst": difficulty, ...}` (formato do módulo de exploração),
    subtraindo `base = (bx, by)` caso as chaves estejam em coordenadas absolutas.
    """
    bx, by = int(base[0]), int(base[1])
    mapa_obst: Dict[Tuple[int, int], float] = {}
    for (x, y), cell_data in sim_map.map_data.items():
        if isinstance(cell_data, dict):
            difficulty = float(cell_data["obst"])
        else:
            difficulty = float(cell_data[0])
        mapa_obst[(int(x) - bx, int(y) - by)] = difficulty
    return mapa_obst


def eh_intransponivel(x: int, y: int, mapa_obst: Dict[Tuple[int, int], float]) -> bool:
    """
    Retorna True se a célula (x, y) for intransponível:
      - ausente do mapa (região não explorada ou fora dos limites), ou
      - parede (obst >= OBST_WALL).
    """
    obst = mapa_obst.get((x, y))
    if obst is None:
        return True
    return obst >= OBST_WALL

def tracar_caminho_grid(x1: int, y1: int, x2: int, y2: int) -> list[tuple[int, int]]:
    dx = x2 - x1
    dy = y2 - y1
    caminho: list[Tuple[int, int]] = []
    passos = max(abs(dx), abs(dy))

    if passos <= 1:
        return caminho

    passo_x = dx/passos
    passo_y = dy/passos
    x = x1
    y = y1

    for _ in range(passos - 1):
        x += passo_x
        y += passo_y
        caminho.append((round(x), round(y)))

    return caminho


def contar_qtd_de_obstaculos(cx,cy,mapa_obst, raio = 2) -> int:
    count = 0
    for dx in range(cx-raio,cx+raio+1):
        for dy in range(cy-raio,cy+raio+1):
            if eh_intransponivel(dx, dy, mapa_obst):
                count += 1
    return count


def densidade_dos_obstaculos(x1, y1, x2, y2, mapa_obs, raio = 2):
    d = distancia(x1, y1, x2, y2)
    if d == 0 :
        return 0.0

    caminho = tracar_caminho_grid(round(x1), round(y1), round(x2), round(y2))


    obstaculos = None

    for x, y in caminho:
        if eh_intransponivel(x, y, mapa_obs):
            obstaculos = (x,y)
            break

    if obstaculos is None:
        return 0.0

    qtd_obstaculo = contar_qtd_de_obstaculos(obstaculos[0],obstaculos[1],mapa_obs,raio)

    return qtd_obstaculo


def precalcular_distancia_dos_pares(lista_ids,vitimas,mapa_obst,raio = 2):

    #pegmaos a coordenada de cada vitima no mapa descoberto
    coords = { BASE_ID: (0, 0)}

    for v_id in lista_ids:
        coords[v_id] = (vitimas[v_id]["x_rel"], vitimas[v_id]["y_rel"])


    #Vamos calcular a distância uma unica vez para cada par (u->v) presente no mapa
    tabela = {}
    pontos = list(coords.keys())

    for a in pontos:
        x1,y1 = coords[a]
        for b in pontos:
            if a == b:
                continue
            x2,y2 = coords[b]
            d = distancia(x1,y1,x2,y2)
            dens = densidade_dos_obstaculos(x1,y1,x2,y2,mapa_obst,raio)
            tabela[(a,b)] = (d, dens)

    return tabela





