"""Socorrista. O mestre (rescuers[0]) reúne os mapas dos cinco exploradores,
planeja a rota de cada socorrista (clustering + algoritmo genético) e cada
socorrista executa a sua rota com A*, preservando a ordem recebida."""
from pathlib import Path
import heapq
import math
import random

from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map
from victim_models import predict_victim

## Arquivos necessários para o clustering e o sequenciamento
from clustering_e_atribuicao import executar_clustering, atribuir_clusters
from custo_obstaculos import carregar_mapa_obstaculos_sim
from ag_sequenciador import rodar_ag

# ============================================================
# CONFIGURAÇÕES
# ============================================================

ALPHA_BARRIER = 6
LIMIT_BARRIER = 25

SKIPPED_VICTIM_DISTANCE_FACTOR = 1.2

MIN_REMAINING_TIME = 80.0

REVISIT_PENALTY = 5.0

# Desenha o mapa recebido no terminal (5 vezes, uma por socorrista).
DRAW_MAP_ON_RECEIVE = False


class Rescuer(AbstAgent):

    def __init__(self, env, config_file, maps_dir, expected=None):
        super().__init__(env, config_file)

        # --- Coordenação (usada só pelo mestre) ---
        self.expected = set(expected or [])
        self.received = {}
        self.maps_dir = Path(maps_dir)
        self.rescuers = []

        # Base no sistema de coordenadas do mapa dos exploradores (absoluto).
        self.base = tuple(env.dic["BASE"])

        self.map = None
        self.victims = {}

        # Rota recebida do algoritmo genético: lista de (x_rel, y_rel, v_id)
        # na ordem de socorro. Nunca é alterada depois de recebida.
        self.rota = []

        # Fila de trabalho (cópia da rota); a vítima socorrida sai dela.
        self.pending_victims = []

        # Vítima temporariamente ignorada.
        self.standby_victim = None

        # Índice da vítima selecionada na fila.
        self.rescue_position = 0

        # Posição atual do socorrista (coordenadas do mapa; começa na base).
        self.x, self.y = self.base

        # Controle do destino e caminho.
        self.current_victim = None
        self.path = []

        # Controle do desvio.
        self.detour_used = False
        self.detour_progress = False

        # Controle de tempo e deslocamento.
        self.plan_rtime = self.TLIM
        self.plan_walk_time = 0.0
        self.plan_visited = {self.base}
        self._astar_min_difficulty = 1.0

        # Controle de retorno à base.
        self.returning_to_base = False
        self.finished = False

        # Comparação entre ordem recebida e ordem de salvamento.
        self.original_order = []
        self.rescued_order = []
        self.comparison_printed = False

        self.set_state(VS.IDLE)

    # ============================================================
    # COORDENAÇÃO DOS CINCO SOCORRISTAS (mestre)
    # ============================================================

    def set_rescuers(self, rescuers):
        self.rescuers = list(rescuers)

    def merge_maps(self, name, explored_map, victims):
        if name in self.received:
            return
        self.received[name] = (explored_map, dict(victims))
        if self.expected.issubset(self.received):
            merged = Map()
            merged_victims = {}
            for agent_map, _ in self.received.values():
                merged.merge(agent_map)
            for _, agent_victims in self.received.values():
                for victim_id, observation in agent_victims.items():
                    if victim_id not in merged_victims or not merged_victims[victim_id][1]:
                        merged_victims[victim_id] = observation
            merged.to_csv(self.maps_dir / "map.csv", self.get_env().dic["BASE"])
            rotas = self._planejamento_socorro(merged, merged_victims)
            for num_soc, rescuer in enumerate(self.rescuers, 1):
                rescuer.receive_map(merged, merged_victims, rotas[num_soc])

    def _planejamento_socorro(self, merged_map, merged_victims):
        random.seed(42)

        bx, by = self.get_env().dic["BASE"]
        vitimas = {}

        # Converte as vítimas para o formato do clustering e do algoritmo genético
        for v_id, (target, signals) in merged_victims.items():
            if isinstance(signals, (list, tuple)) and len(signals) >= 13:
                idade = int(round(float(signals[1])))
                tri, sobr = predict_victim(signals)
                sobr = max(0.0, min(1.0, float(sobr)))
            else:
                idade = 0
                tri = 0
                sobr = 0.5

            vitimas[int(v_id)] = {
                "id": int(v_id),
                "x_rel": float(target[0] - bx),
                "y_rel": float(target[1] - by),
                "idade": idade,
                "tri": int(tri) if tri != -1 else 0,
                "sobr": float(sobr) if sobr != -1 else 0.5,
            }

        # Mapa de obstáculos, nas coordenadas da base
        mapa_obst = carregar_mapa_obstaculos_sim(merged_map, base=(bx, by))

        # Clustering
        clusters = executar_clustering(vitimas, n_clusters=5, seed=42)
        socorristas = atribuir_clusters(clusters, vitimas)

        # Sequenciamento: cada rota é uma lista de (x_rel, y_rel, v_id)
        rotas = {}
        for num_soc in range(1, 6):
            lista_ids = socorristas[num_soc]["ids"]
            resultado = rodar_ag(lista_ids, vitimas, mapa_obst=mapa_obst, peso_obstaculo=1.0)
            rota = resultado["rota"]
            rotas[num_soc] = [
                (int(round(vitimas[v_id]["x_rel"])), int(round(vitimas[v_id]["y_rel"])), int(v_id))
                for v_id in rota
            ]

            caminho_txt = self.maps_dir / f"cluster_{num_soc}.txt"
            with open(caminho_txt, mode="w", encoding="utf-8") as f:
                for x_rel, y_rel, v_id in rotas[num_soc]:
                    f.write(f"{v_id}\n")

            # print(
            #     f"[DEBUG] SOC_{num_soc}: resultado['rota'] -> "
            #     f"tipo={type(rota).__name__}, tamanho={len(rota)}, "
            #     f"primeiros={list(rota)[:3]!r}"
            # )
            # print(  #acho que vale a pena colocar em um loop
            #     f"[DEBUG] SOC_{num_soc}: rotas[num_soc] -> "
            #     f"primeiros={rotas[num_soc][:3]!r}"
            # )
            # print(
            #     f"SOC_{num_soc} | vitimas={len(rota):3d} | "
            #     f"dist={resultado['distancia']:6.2f} | "
            #     f"bloq={resultado['trechos_bloqueados']:2d}"
            # )

        return rotas

    def receive_map(self, merged_map, victims, rota=None):
        """Chamado pelo mestre; dispara o socorro deste socorrista."""
        self.go_save_victims(merged_map, victims, rota)

    # ============================================================
    # RECEBIMENTO DAS VÍTIMAS
    # ============================================================

    def go_save_victims(self, map, victims, rota=None):

        print(f"\n*** RESCUER {self.NAME} ***")

        self.map = map
        self.victims = victims

        bx, by = self.base

        # Sem rota explícita, usa a ordem do dicionário de vítimas.
        if rota is None:
            rota = [(coord[0] - bx, coord[1] - by, seq)
                    for seq, (coord, _) in victims.items()]

        # Preserva a ordem recebida do algoritmo genético.
        self.rota = [tuple(r) for r in rota]
        self.pending_victims = list(self.rota)

        print(
            f"[DEBUG] {self.NAME}: self.rota -> tipo={type(self.rota).__name__}, "
            f"tamanho={len(self.rota)}, primeiros={self.rota[:3]!r}"
        )

        # Guarda a ordem recebida para comparar no final.
        self.original_order = [v_id for _, _, v_id in self.rota]
        self.rescued_order = []
        self.comparison_printed = False

        self.standby_victim = None
        self.rescue_position = 0

        self.x, self.y = self.base

        self.current_victim = None
        self.path = []

        self.detour_used = False
        self.detour_progress = False

        self.plan_rtime = self.TLIM
        self.plan_walk_time = 0.0
        self.plan_visited = {self.base}

        self.returning_to_base = False
        self.finished = False

        self.__compute_min_difficulty()

        #print("\n--- ORDEM ORIGINAL DAS VÍTIMAS ---")

        # for position, (x_rel, y_rel, v_id) in enumerate(self.rota, start=1):
        #     print(
        #         f"{self.NAME} {position}. Vítima {v_id} - "
        #         f"Coordenadas: ({x_rel}, {y_rel})"
        #     )

        print(f"{self.NAME} Map received from explorer")

        if DRAW_MAP_ON_RECEIVE:
            self.map.draw()

        self.set_state(VS.ACTIVE)

    # ============================================================
    # UTILITÁRIOS
    # ============================================================

    @staticmethod
    def __distance(pos1, pos2):

        return math.hypot(
            pos1[0] - pos2[0],
            pos1[1] - pos2[1]
        )

    def __victim_position(self, record):
        """record = (x_rel, y_rel, v_id) -> posição no sistema do mapa."""

        x_rel, y_rel, _ = record

        return (
            int(round(x_rel)) + self.base[0],
            int(round(y_rel)) + self.base[1]
        )

    def __get_cell(self, pos):
        """Devolve sempre (dificuldade, id_vitima, acoes) ou None."""

        if self.map is None or not self.map.in_map(pos):
            return None

        try:
            cell = self.map.get(pos)

        except (KeyError, IndexError, TypeError):
            return None

        if cell is None:
            return None

        # O Map atual guarda cada célula como dict.
        if isinstance(cell, dict):
            try:
                return (cell["obst"], cell["id"], cell["actions"])
            except KeyError:
                return None

        # Compatibilidade com formato em tupla/lista.
        return tuple(cell)[:3]

    def __compute_min_difficulty(self):

        difficulties = []

        for pos in getattr(self.map, "map_data", {}):

            cell = self.__get_cell(pos)

            if cell is not None and cell[0] > 0:
                difficulties.append(cell[0])

        self._astar_min_difficulty = (
            min(difficulties) if difficulties else 1.0
        )

    def __transition_is_clear(self, pos, dx, dy):

        cell = self.__get_cell(pos)

        if cell is None:
            return False

        _, _, actions_res = cell

        action_index = None

        for index, increment in self.AC_INCR.items():

            if increment == (dx, dy):
                action_index = index
                break

        if action_index is None:
            return False

        if not isinstance(action_index, int):
            return False

        if action_index < 0 or action_index >= len(actions_res):
            return False

        next_pos = (
            pos[0] + dx,
            pos[1] + dy
        )

        if not self.map.in_map(next_pos):
            return False

        return actions_res[action_index] == VS.CLEAR

    # ============================================================
    # ALGORITMO A*
    # ============================================================

    def __heuristic(self, pos, goal):

        min_step_scale = min(
            self.COST_LINE,
            self.COST_DIAG / math.sqrt(2.0)
        )

        return (
            self.__distance(pos, goal)
            * min_step_scale
            * self._astar_min_difficulty
        )

    def __get_neighbors(self, pos):

        neighbors = []

        cell = self.__get_cell(pos)

        if cell is None:
            return neighbors

        _, _, actions_res = cell

        for i, result in enumerate(actions_res):

            if result != VS.CLEAR:
                continue

            if i not in self.AC_INCR:
                continue

            dx, dy = self.AC_INCR[i]

            next_pos = (
                pos[0] + dx,
                pos[1] + dy
            )

            if not self.map.in_map(next_pos):
                continue

            next_cell = self.__get_cell(next_pos)

            if next_cell is None:
                continue

            difficulty = next_cell[0]

            if dx == 0 or dy == 0:
                step_cost = self.COST_LINE * difficulty
            else:
                step_cost = self.COST_DIAG * difficulty

            planning_cost = step_cost

            if next_pos in self.plan_visited:
                planning_cost += REVISIT_PENALTY

            neighbors.append(
                (next_pos, planning_cost, dx, dy)
            )

        return neighbors

    def __a_star(self, start, goal):

        start = tuple(start)
        goal = tuple(goal)

        if start == goal:
            return []

        if (
            self.__get_cell(start) is None
            or self.__get_cell(goal) is None
        ):
            return None

        open_heap = []
        counter = 0

        g_score = {start: 0.0}
        came_from = {}
        closed = set()

        heapq.heappush(
            open_heap,
            (
                self.__heuristic(start, goal),
                0.0,
                counter,
                start
            )
        )

        while open_heap:

            _, popped_g, _, current = heapq.heappop(open_heap)

            if current in closed:
                continue

            if popped_g > g_score.get(
                current,
                float("inf")
            ):
                continue

            if current == goal:

                path = []
                node = goal

                while node != start:

                    previous = came_from.get(node)

                    if previous is None:
                        return None

                    path.append((
                        node[0] - previous[0],
                        node[1] - previous[1]
                    ))

                    node = previous

                path.reverse()

                return path

            closed.add(current)

            for neighbor, step_cost, dx, dy in (
                self.__get_neighbors(current)
            ):

                if neighbor in closed:
                    continue

                tentative_g = (
                    g_score[current] + step_cost
                )

                if tentative_g < g_score.get(
                    neighbor,
                    float("inf")
                ):

                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g

                    counter += 1

                    f_score = (
                        tentative_g
                        + self.__heuristic(neighbor, goal)
                    )

                    heapq.heappush(
                        open_heap,
                        (
                            f_score,
                            tentative_g,
                            counter,
                            neighbor
                        )
                    )

        return None

    def __path_cost(self, start, path):

        x, y = start
        total = 0.0

        for dx, dy in path:

            x += dx
            y += dy

            cell = self.__get_cell((x, y))

            if cell is None:
                return float("inf")

            difficulty = cell[0]

            if dx == 0 or dy == 0:
                total += self.COST_LINE * difficulty
            else:
                total += self.COST_DIAG * difficulty

        return total

    # ============================================================
    # DETECÇÃO DE BARREIRAS
    # ============================================================

    def __bresenham_cells(self, start, goal):

        x0, y0 = start
        x1, y1 = goal

        cells = []

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)

        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        err = dx - dy

        while True:

            cells.append((x0, y0))

            if x0 == x1 and y0 == y1:
                break

            e2 = 2 * err

            if e2 > -dy:
                err -= dy
                x0 += sx

            if e2 < dx:
                err += dx
                y0 += sy

        return cells

    def __first_blocking_transition(self, start, goal):
        """Retorna (posição, (dx, dy)) da primeira transição bloqueada
        na linha direta start->goal, ou None se a linha estiver livre."""

        cells = self.__bresenham_cells(start, goal)

        for current, nxt in zip(cells, cells[1:]):

            dx = nxt[0] - current[0]
            dy = nxt[1] - current[1]

            if not self.__transition_is_clear(current, dx, dy):
                return current, (dx, dy)

        return None

    def __blocked_edges_in_window(self, center):
        """Conta arestas ORTOGONAIS bloqueadas numa janela centrada em
        'center'. Não exige que o vizinho esteja no mapa, pois paredes
        normalmente não estão."""

        cx, cy = center

        blocked_edges = set()

        for x in range(
            cx - ALPHA_BARRIER,
            cx + ALPHA_BARRIER + 1
        ):

            for y in range(
                cy - ALPHA_BARRIER,
                cy + ALPHA_BARRIER + 1
            ):

                pos = (x, y)

                cell = self.__get_cell(pos)

                if cell is None:
                    continue
                if cell[0] >= VS.OBST_WALL:
                    continue
                _, _, actions_res = cell

                for i, result in enumerate(actions_res):

                    if result == VS.CLEAR or i not in self.AC_INCR:
                        continue
                    
                    dx, dy = self.AC_INCR[i]

                    # Ignora diagonais.
                    if dx != 0 and dy != 0:
                        continue

                    neighbor = (x + dx, y + dy)

                    blocked_edges.add(
                        tuple(sorted((pos, neighbor)))
                    )

        return len(blocked_edges)

    def __has_extensive_barrier(self, target, seq):

        start = (self.x, self.y)
        target = tuple(target)

        block = self.__first_blocking_transition(start, target)

        if block is None:

            # print(
            #     f"{self.NAME} [BARRIER] Victim {seq} at {target}: "
            #     f"no barrier on the direct line."
            # )

            return False

        block_pos, (bdx, bdy) = block

        extent = self.__blocked_edges_in_window(block_pos)

        is_long = extent >= LIMIT_BARRIER

        print(
            f"{self.NAME} [BARRIER] Victim {seq} at {target}: "
            # f"barrier detected at map position {block_pos} "
            # f"(direction {(bdx, bdy)}); blocked_edges={extent}; "
            # f"limit={LIMIT_BARRIER} -> "
            # f"{'EXTENSIVE' if is_long else 'short, keeping normal sequence'}"
        )

        return is_long

    # ============================================================
    # GERENCIAMENTO DA FILA
    # ============================================================

    def __find_next_accessible_victim_position(self):

        # Começa na posição 1, pois a posição 0 é a vítima prioritária.

        for i in range(1, len(self.pending_victims)):

            seq = self.pending_victims[i][2]

            target = self.__victim_position(
                self.pending_victims[i]
            )

            block = self.__first_blocking_transition(
                (self.x, self.y),
                target
            )

            if block is None:

                print(
                    f"{self.NAME} [DETOUR SEARCH] Victim {seq} "
                    f"(queue pos {i}) has no barrier -> chosen."
                )

                return i

            # print(
            #     f"{self.NAME} [DETOUR SEARCH] Victim {seq} "
            #     f"(queue pos {i}) blocked at map position "
            #     f"{block[0]} -> skipped."
            # )

        print(
            f"{self.NAME} [DETOUR SEARCH] "
            f"No accessible victim found."
        )

        return None

    def __select_victim(self):

        if not self.pending_victims:
            return False

        # Primeira seleção: verifica se a vítima prioritária
        # precisa permanecer temporariamente em standby.

        if not self.detour_used:

            self.rescue_position = 0

            first_seq = self.pending_victims[0][2]

            first_target = self.__victim_position(
                self.pending_victims[0]
            )

            if self.__has_extensive_barrier(first_target, first_seq):

                alternative_position = (
                    self.__find_next_accessible_victim_position()
                )

                if alternative_position is not None:

                    self.standby_victim = (
                        self.pending_victims[0]
                    )

                    self.detour_used = True
                    self.detour_progress = False

                    self.rescue_position = alternative_position

                    skipped = [
                        record[2]
                        for record in
                        self.pending_victims[:alternative_position]
                    ]

                    new_seq = self.pending_victims[
                        alternative_position
                    ][2]

                    print(
                        f"{self.NAME} [SEQUENCE CHANGED] Detour started: "
                        f"victim {first_seq} in standby; skipped victims "
                        f"{skipped}; pointer jumped to queue pos "
                        f"{alternative_position} (victim {new_seq})."
                    )

                #else:
                    
                    # print(
                    #     f"{self.NAME} [SEQUENCE KEPT] Extensive barrier "
                    #     f"for victim {first_seq}, but no alternative "
                    #     f"victim; keeping original sequence."
                    # )

        if not (
            0 <= self.rescue_position
            < len(self.pending_victims)
        ):
            self.rescue_position = 0

        record = self.pending_victims[self.rescue_position]

        seq = record[2]

        target = self.__victim_position(record)

        self.current_victim = seq

        self.path = self.__a_star(
            (self.x, self.y),
            target
        )

        if self.path is None:

            print(
                f"{self.NAME} No known path to victim {seq}"
            )

            self.current_victim = None

            return False

        return True

    def __check_route_change(self):

        if not self.detour_used:
            return False

        if not self.detour_progress:
            return False

        if self.standby_victim is None:
            return False

        if self.standby_victim not in self.pending_victims:

            self.standby_victim = None
            self.rescue_position = 0

            return True

        standby_position = self.pending_victims.index(
            self.standby_victim
        )

        standby_seq = self.standby_victim[2]

        next_position = self.rescue_position

        if next_position >= len(self.pending_victims):

            self.rescue_position = standby_position

            print(
                f"{self.NAME} [SEQUENCE RESTORED] Detour list "
                f"exhausted; pointer back to standby victim "
                f"{standby_seq} (queue pos {standby_position})."
            )

            return True

        if next_position == standby_position:
            return False

        standby_pos = self.__victim_position(
            self.standby_victim
        )

        next_pos = self.__victim_position(
            self.pending_victims[next_position]
        )

        agent_pos = (self.x, self.y)

        distance_standby = self.__distance(
            agent_pos,
            standby_pos
        )

        distance_next = self.__distance(
            agent_pos,
            next_pos
        )

        threshold = (
            SKIPPED_VICTIM_DISTANCE_FACTOR
            * distance_next
        )

        if distance_standby > threshold:
            return False

        block = self.__first_blocking_transition(
            agent_pos,
            standby_pos
        )

        if block is not None:

            print(
                f"{self.NAME} [STANDBY CHECK] Close enough, but "
                f"barrier toward victim {standby_seq} at map "
                f"position {block[0]}; staying on detour."
            )

            return False

        new_path = self.__a_star(
            agent_pos,
            standby_pos
        )

        if new_path is None:

            print(
                f"{self.NAME} [STANDBY CHECK] No known path to "
                f"standby victim {standby_seq}; staying on detour."
            )

            return False

        self.rescue_position = standby_position

        print(
            f"{self.NAME} [SEQUENCE RESTORED] Returning to original "
            f"sequence: pointer back to victim {standby_seq} "
            f"(queue pos {standby_position}). "
            f"Remaining queue: "
            f"{[record[2] for record in self.pending_victims]}"
        )

        return True

    def __remove_rescued_victim(self):

        if not self.pending_victims:

            self.current_victim = None
            self.path = []
            self.rescue_position = 0

            return

        rescued_position = self.rescue_position

        if not (
            0 <= rescued_position
            < len(self.pending_victims)
        ):

            self.current_victim = None
            self.path = []
            self.rescue_position = 0

            return

        rescued_record = self.pending_victims[
            rescued_position
        ]

        x_rel, y_rel, rescued_seq = rescued_record

        # Registra a ordem real de salvamento.
        self.rescued_order.append(rescued_seq)

        was_standby = (
            self.standby_victim is not None
            and rescued_record == self.standby_victim
        )

        # Remove somente a vítima efetivamente socorrida.
        # A ordem relativa das outras vítimas é preservada.

        self.pending_victims.pop(rescued_position)

        # print(
        #     f"{self.NAME} Victim {rescued_seq} rescued at "
        #     f"({x_rel}, {y_rel}) and removed from queue."
        # )

        if was_standby:

            self.standby_victim = None
            self.detour_progress = False
            self.rescue_position = 0

            print(
                f"{self.NAME} [SEQUENCE RESTORED] Standby victim "
                f"{rescued_seq} rescued; continuing original order: "
                f"{[record[2] for record in self.pending_victims]}"
            )

        elif self.detour_used:

            self.detour_progress = True

            # Após pop(), a próxima vítima ocupa o mesmo índice.
            if self.rescue_position >= len(
                self.pending_victims
            ):
                self.rescue_position = 0

        else:

            self.rescue_position = 0

        self.current_victim = None
        self.path = []

    # ============================================================
    # CONTROLE DE TEMPO
    # ============================================================

    def __has_time_for_victim_and_return(
        self,
        target,
        outbound_path
    ):

        return_path = self.__a_star(
            target,
            self.base
        )

        if return_path is None:
            return False

        outbound_cost = self.__path_cost(
            (self.x, self.y),
            outbound_path
        )

        return_cost = self.__path_cost(
            target,
            return_path
        )

        required = (
            outbound_cost
            + self.COST_FIRST_AID
            + return_cost
        )

        remaining = self.get_rtime()

        self.plan_rtime = remaining

        return (
            remaining > MIN_REMAINING_TIME
            and required <= remaining
        )

    def __must_return_for_time(self):

        remaining = self.get_rtime()

        self.plan_rtime = remaining

        if remaining <= MIN_REMAINING_TIME:
            return True

        if self.returning_to_base:
            return False

        if self.current_victim is None:
            return False

        if not (
            0 <= self.rescue_position
            < len(self.pending_victims)
        ):
            return True

        target = self.__victim_position(
            self.pending_victims[self.rescue_position]
        )

        outbound_cost = self.__path_cost(
            (self.x, self.y),
            self.path
        )

        return_path = self.__a_star(
            target,
            self.base
        )

        if return_path is None:
            return True

        return_cost = self.__path_cost(
            target,
            return_path
        )

        required = (
            outbound_cost
            + self.COST_FIRST_AID
            + return_cost
        )

        return required > remaining

    def __update_remaining_time(self):

        self.plan_rtime = self.get_rtime()

        return self.plan_rtime

    # ============================================================
    # RETORNO À BASE
    # ============================================================

    def __start_return_to_base(self):

        self.returning_to_base = True

        self.current_victim = None

        self.path = self.__a_star(
            (self.x, self.y),
            self.base
        )

        if self.path is None:

            print(
                f"{self.NAME} ERROR: "
                f"No known path back to base."
            )

            return False

        print(
            f"{self.NAME} Returning to base."
        )

        return True

    # ============================================================
    # EXECUÇÃO DE UM MOVIMENTO
    # ============================================================

    def __execute_one_step(self):

        if not self.path:
            return True

        if (
            not self.returning_to_base
            and self.__must_return_for_time()
        ):

            if not self.__start_return_to_base():
                return False

            if not self.path:
                return True

        dx, dy = self.path[0]

        next_pos = (
            self.x + dx,
            self.y + dy
        )

        walked = self.walk(dx, dy)

        if walked == VS.EXECUTED:

            next_cell = self.__get_cell(next_pos)

            if next_cell is not None:

                difficulty = next_cell[0]

                if dx == 0 or dy == 0:
                    self.plan_walk_time += (
                        self.COST_LINE * difficulty
                    )
                else:
                    self.plan_walk_time += (
                        self.COST_DIAG * difficulty
                    )

            self.x += dx
            self.y += dy

            self.path.pop(0)

            self.plan_visited.add(
                (self.x, self.y)
            )

            self.__update_remaining_time()

            # Chegada à vítima.
            if (
                not self.returning_to_base
                and self.current_victim is not None
                and not self.path
            ):

                if self.first_aid():

                    self.__remove_rescued_victim()

                else:

                    print(
                        f"{self.NAME} First aid failed. "
                        f"Returning to base."
                    )

                    self.current_victim = None
                    self.path = []

                    if not self.__start_return_to_base():
                        return False

            # Chegada à base.
            if (
                self.returning_to_base
                and (self.x, self.y) == self.base
            ):

                self.finished = True

                print(
                    f"{self.NAME} Returned to base. "
                    f"Rescue finished."
                )

                return False

            return True

        # Falha no movimento.
        print(
            f"{self.NAME} Walk failed at "
            f"({self.x}, {self.y}); replanning."
        )

        self.__update_remaining_time()

        if self.returning_to_base:

            self.path = self.__a_star(
                (self.x, self.y),
                self.base
            )

            if self.path is None:
                print(
                    f"{self.NAME} Cannot find path to base."
                )
                return False

            return True

        if self.current_victim is not None:

            target = self.__victim_position(
                self.pending_victims[self.rescue_position]
            )

            self.path = self.__a_star(
                (self.x, self.y),
                target
            )

            if self.path is None:

                print(
                    f"{self.NAME} No alternative path "
                    f"to victim {self.current_victim}."
                )

                if not self.__start_return_to_base():
                    return False

        return True

    # ============================================================
    # COMPARAÇÃO DAS ORDENS
    # ============================================================

    def __print_order_comparison(self):

        # Imprime apenas uma vez por execução.
        if self.comparison_printed:
            return

        self.comparison_printed = True

        original = self.original_order
        rescued = self.rescued_order

        position_of = {
            seq: index + 1
            for index, seq in enumerate(original)
        }

        # print(f"\n--- {self.NAME} COMPARAÇÃO: ORDEM RECEBIDA x ORDEM DE SALVAMENTO ---")
        # print(f"Ordem recebida: {original}")
        # print(f"Ordem salva   : {rescued}")

        if not rescued:
            print("Nenhuma vítima foi salva.")
            print(f"Não salvas: {original}")
            return

        print(
            f"\n{'#':>3} | {'Esperada':>9} | {'Salva':>9} | "
            f"{'Pos. original':>13} | Situação"
        )

        differences = 0

        for k, seq in enumerate(rescued):

            expected = original[k] if k < len(original) else None
            same = (expected == seq)

            if not same:
                differences += 1

            print(
                f"{k + 1:>3} | "
                f"{str(expected):>9} | "
                f"{seq:>9} | "
                f"{position_of.get(seq, '?'):>13} | "
                f"{'igual' if same else 'DIFERENTE'}"
            )

        not_rescued = [s for s in original if s not in rescued]

        print(f"\nVítimas salvas: {len(rescued)} de {len(original)}")
        print(f"Não salvas    : {not_rescued}")

        if differences == 0:
            print(
                "Resultado: a ordem de salvamento seguiu exatamente "
                "a ordem recebida."
            )
        else:
            print(
                f"Resultado: {differences} posição(ões) divergem da "
                f"ordem recebida (desvio de rota)."
            )

    # ============================================================
    # CICLO DE DELIBERAÇÃO
    # ============================================================

    def __deliberate_step(self) -> bool:

        if self.finished:
            return False

        # Não existem mais vítimas: retornar à base.
        if (
            not self.pending_victims
            and not self.returning_to_base
        ):

            if not self.__start_return_to_base():
                return False

        # --------------------------------------------------------
        # Retorno à base
        # --------------------------------------------------------

        if self.returning_to_base:

            if (self.x, self.y) == self.base:

                self.finished = True

                print(
                    f"{self.NAME} Returned to base."
                )

                return False

            if not self.path:

                if not self.__start_return_to_base():
                    return False

            return self.__execute_one_step()

        # --------------------------------------------------------
        # Seleção da próxima vítima
        # --------------------------------------------------------

        if self.current_victim is None:

            if not self.pending_victims:

                if not self.__start_return_to_base():
                    return False

                return True

            # Sem desvio, sempre começa pela primeira vítima.
            if not self.detour_used:

                self.rescue_position = 0

            elif self.detour_progress:

                self.__check_route_change()

            # Verifica se ainda existe tempo.
            if (
                self.__update_remaining_time()
                <= MIN_REMAINING_TIME
            ):

                if not self.__start_return_to_base():
                    return False

                return True

            # Seleciona a vítima seguindo a fila.
            if not self.__select_victim():

                print(
                    f"{self.NAME} Unable to plan next victim."
                )

                if not self.__start_return_to_base():
                    return False

                return True

            target = self.__victim_position(
                self.pending_victims[self.rescue_position]
            )

            # Verifica o tempo para resgate e retorno.
            if not self.__has_time_for_victim_and_return(
                target,
                self.path
            ):

                print(
                    f"{self.NAME} Insufficient time for "
                    f"victim {self.current_victim}. "
                    f"Returning to base."
                )

                if not self.__start_return_to_base():
                    return False

                return True

            # Vítima já está na posição atual.
            if not self.path:

                if self.first_aid():

                    self.__remove_rescued_victim()

                else:

                    print(
                        f"{self.NAME} First aid failed. "
                        f"Returning to base."
                    )

                    self.current_victim = None
                    self.path = []

                    if not self.__start_return_to_base():
                        return False

                return True

        # --------------------------------------------------------
        # Verificação de tempo antes do movimento
        # --------------------------------------------------------

        if self.__must_return_for_time():

            if not self.__start_return_to_base():
                return False

            return True

        # --------------------------------------------------------
        # Caminhada até a vítima
        # --------------------------------------------------------

        if not self.path:

            if self.current_victim is not None:

                if self.first_aid():

                    self.__remove_rescued_victim()

                else:

                    self.current_victim = None
                    self.path = []

                    if not self.__start_return_to_base():
                        return False

            return True

        return self.__execute_one_step()

    def deliberate(self) -> bool:

        keep_going = self.__deliberate_step()

        # Qualquer término (base alcançada, erro de caminho, falta de
        # tempo) passa por aqui e imprime a comparação uma única vez.
        if not keep_going:
            self.__print_order_comparison()

        return keep_going