"""Agente explorador Online DFS com setores radiais, contorno entre setores e retorno otimizado."""
import heapq
import math

from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map

#padrão da busca do DFS
CARDINAL = [(0, -1, 0), (1, 0, 2), (0, 1, 4), (-1, 0, 6)]
#para se mover nas diagonais em cantos onde é mais acessível
DIAGONAL = [(1, -1, 1), (1, 1, 3), (-1, 1, 5), (-1, -1, 7)]

#Todas as direções para checar paredes, fazer o backtrack e retorno a base
DIRECTIONS = [(0, -1, 0), (1, -1, 1), (1, 0, 2), (1, 1, 3),
              (0, 1, 4), (-1, 1, 5), (-1, 0, 6), (-1, -1, 7)]
CSV_FIELDS = ["x_rel", "y_rel", "obst", "id", "idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim", "gcs", "avpu", "tri", "sobr"]
SIGNAL_FIELDS = ["idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim", "gcs", "avpu"]


def balanced_sectors(width, height, base, count, overlap):
    """Divide as células por quantis do ângulo, balanceando bases excêntricas."""
    bx, by = base
    cells = [(x, y) for x in range(width) for y in range(height) if (x, y) != base]
    cells.sort(key=lambda p: (math.degrees(math.atan2(p[1] - by, p[0] - bx)) % 360,
                              math.dist(p, base), p))
    cores = [cells[len(cells) * i // count:len(cells) * (i + 1) // count]
             for i in range(count)]
    sectors = [set(core) for core in cores]
    for i, core in enumerate(cores):
        padding = math.ceil(len(core) * overlap / 2)
        start = len(cells) * i // count
        end = len(cells) * (i + 1) // count
        for k in range(1, padding + 1):
            sectors[i].add(cells[(start - k) % len(cells)])
            sectors[i].add(cells[(end - 1 + k) % len(cells)])
        sectors[i].add(base)
    return sectors


class ExplorationCoordinator:
    """Compartilha observações, coordena DFS online por setor e permite avançar
    por outras áreas para contornar paredes ou ajudar setores restantes."""

    def __init__(self, sectors, base=None, cost_line=1.0, cost_diag=1.5):
        self.sectors = sectors
        self.count = len(sectors)
        self.base = base
        self.cost_line = cost_line
        self.cost_diag = cost_diag
        self.visited = set()
        self.blocked = set()
        self.known_free = {}
        self.actions = {}
        self.coverage = [0] * self.count
        self.claims = {}
        self.parked = set()
        self.finished = set()
        self.closing = False
        self.dist_to_base = {}
        self.next_to_base = {}

    def _step_factor(self, a, b):
        return self.cost_diag if (a[0] != b[0] and a[1] != b[1]) else self.cost_line

    def _relax_return_tree(self, seed_cells):
        """Atualiza incrementalmente o menor custo de retorno à base via Dijkstra reverso."""
        if self.base is None or self.base not in self.known_free:
            return
        if self.base not in self.dist_to_base:
            self.dist_to_base[self.base] = 0.0
            self.next_to_base[self.base] = None

        heap = []
        for u in seed_cells:
            if u not in self.known_free:
                continue
            best_d = self.dist_to_base.get(u, math.inf)
            best_nxt = self.next_to_base.get(u)
            actions_u = self.actions.get(u)
            if actions_u is not None:
                for dx, dy, idx in DIRECTIONS:
                    if actions_u[idx] != VS.CLEAR:
                        continue
                    v = (u[0] + dx, u[1] + dy)
                    dv = self.dist_to_base.get(v)
                    if dv is None:
                        continue
                    cand = dv + self._step_factor(u, v) * self.known_free[v]
                    if cand < best_d - 1e-9:
                        best_d = cand
                        best_nxt = v
            if best_d < self.dist_to_base.get(u, math.inf) - 1e-9:
                self.dist_to_base[u] = best_d
                self.next_to_base[u] = best_nxt
            if u in self.dist_to_base:
                heapq.heappush(heap, (self.dist_to_base[u], u))

        while heap:
            du, u = heapq.heappop(heap)
            if du > self.dist_to_base.get(u, math.inf) + 1e-9:
                continue
            diff_u = self.known_free[u]
            for dx, dy, _ in DIRECTIONS:
                w = (u[0] + dx, u[1] + dy)
                if w not in self.known_free or w == self.base:
                    continue
                cand = du + self._step_factor(w, u) * diff_u
                if cand < self.dist_to_base.get(w, math.inf) - 1e-9:
                    self.dist_to_base[w] = cand
                    self.next_to_base[w] = u
                    heapq.heappush(heap, (cand, w))

    def observe(self, agent, coord, difficulty, actions):
        if self.base is None:
            self.base = coord
        if coord not in self.visited:
            self.visited.add(coord)
            self.coverage[agent] += 1
        self.claims.pop(coord, None)
        self.known_free[coord] = difficulty
        self.actions[coord] = list(actions)
        for dx, dy, idx in DIRECTIONS:
            q = (coord[0] + dx, coord[1] + dy)
            if actions[idx] == VS.WALL:
                self.blocked.add(q)
        self._relax_return_tree([coord])

    def return_cost_from(self, coord):
        return self.dist_to_base.get(coord, math.inf)

    def return_step_from(self, coord):
        return self.next_to_base.get(coord)

    def shortest_known_path(self, start, goal):
        """Menor caminho real sobre células já conhecidas (8 direções)."""
        if start == goal:
            return []
        dist = {start: 0.0}
        parent = {start: None}
        heap = [(0.0, start)]
        while heap:
            d, cell = heapq.heappop(heap)
            if d > dist.get(cell, math.inf) + 1e-9:
                continue
            if cell == goal:
                path = []
                cur = goal
                while parent[cur] is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            actions = self.actions.get(cell)
            if actions is None:
                continue
            for dx, dy, idx in DIRECTIONS:
                if actions[idx] != VS.CLEAR:
                    continue
                q = (cell[0] + dx, cell[1] + dy)
                if q not in self.known_free:
                    continue
                nd = d + self._step_factor(cell, q) * self.known_free[q]
                if nd < dist.get(q, math.inf) - 1e-9:
                    dist[q] = nd
                    parent[q] = cell
                    heapq.heappush(heap, (nd, q))
        return None

    def _dfs_frontier(self, agent, position, sector, reserve=True):
        """Online DFS dentro do próprio setor; ao travar ou esgotar o setor,
        avança sobre células conhecidas de outras áreas para alcançar novas fronteiras."""
        own = self.sectors[sector]

        stack = [position]
        visited_local = {position}
        while stack:
            cell = stack.pop()
            actions = self.actions.get(cell, [VS.UNK] * 8)
            shift = (agent + cell[0] + 2 * cell[1]) % len(CARDINAL)
            card_dirs = CARDINAL[shift:] + CARDINAL[:shift]
            diag_dirs = DIAGONAL[shift:] + DIAGONAL[:shift]

            for dx, dy, idx in card_dirs + diag_dirs:
                target = (cell[0] + dx, cell[1] + dy)
                if (actions[idx] != VS.CLEAR or target in self.blocked
                        or target in self.claims):
                    continue
                if target not in self.visited and target in own:
                    route = [] if cell == position else self.shortest_known_path(position, cell)
                    if route is None:
                        continue
                    if reserve:
                        self.claims[target] = agent
                    return {
                        "target": target,
                        "parent": cell,
                        "route": route,
                        "sector": sector,
                    }

            known_neighbors = []
            for dx, dy, idx in card_dirs + diag_dirs:
                target = (cell[0] + dx, cell[1] + dy)
                if (actions[idx] == VS.CLEAR and target in own
                        and target in self.known_free and target not in visited_local):
                    known_neighbors.append(target)

            for neighbor in reversed(known_neighbors):
                if neighbor not in visited_local:
                    visited_local.add(neighbor)
                    stack.append(neighbor)

        dist = {position: 0.0}
        parent = {position: None}
        heap = [(0.0, 0, position)]
        tie = 0
        best_local = None
        best_other = None

        while heap:
            d, _, cell = heapq.heappop(heap)
            if d > dist.get(cell, math.inf) + 1e-9:
                continue
            if best_local is not None and d > best_local[0]:
                break
            actions = self.actions.get(cell, [VS.UNK] * 8)
            shift = (agent + cell[0] + 2 * cell[1]) % len(CARDINAL)
            dirs = CARDINAL[shift:] + CARDINAL[:shift] + DIAGONAL[shift:] + DIAGONAL[:shift]
            for dx, dy, idx in dirs:
                if actions[idx] != VS.CLEAR:
                    continue
                target = (cell[0] + dx, cell[1] + dy)
                if target in self.blocked:
                    continue
                if target in self.visited:
                    if target in self.known_free:
                        nd = d + self._step_factor(cell, target) * self.known_free[target]
                        if nd < dist.get(target, math.inf) - 1e-9:
                            dist[target] = nd
                            parent[target] = cell
                            tie += 1
                            heapq.heappush(heap, (nd, tie, target))
                    continue
                if target in self.claims:
                    continue
                if target in own:
                    if best_local is None or d < best_local[0]:
                        best_local = (d, target, cell)
                else:
                    if best_other is None or d < best_other[0]:
                        best_other = (d, target, cell)

        chosen = best_local if best_local is not None else best_other
        if chosen is None:
            return None

        _, target, parent_cell = chosen
        route = []
        cur = parent_cell
        while parent[cur] is not None:
            route.append(cur)
            cur = parent[cur]
        route.reverse()

        if reserve:
            if best_local is None:
                for area_id, area in enumerate(self.sectors):
                    if area_id != sector:
                        area.discard(target)
                own.add(target)
            self.claims[target] = agent

        return {
            "target": target,
            "parent": parent_cell,
            "route": route,
            "sector": sector,
        }

    def next_frontier(self, agent, position, cost_line=1.0, sector=None, reserve=True):
        """Escolhe a próxima fronteira usando Online DFS local + avanço entre setores."""
        sector = agent if sector is None else sector
        return self._dfs_frontier(agent, position, sector, reserve)

    def has_any_frontier(self, position):
        return any(
            self.next_frontier(agent, position, sector=agent, reserve=False) is not None
            for agent in range(self.count)
            if agent not in self.finished
        )

    def release(self, agent, target):
        if target is not None and self.claims.get(target) == agent:
            del self.claims[target]

    def all_parked(self):
        return len(self.parked | self.finished) == self.count and not self.claims

    def set_rescuers(self, rescuers, base):
        self.rescuers = rescuers
        self.base = base
        self.submitted = {}          # sector -> (map, victims)
        self.merged_map = None

    def submit(self, sector, map_obj, victims):
        self.submitted[sector] = (map_obj, victims)
        if len(self.submitted) == self.count:
            self._dispatch()
    def _merge(self):
        merged, victims = Map(), {}
        bx, by = self.base
        for map_obj, vics in self.submitted.values():
            for (x, y) in map_obj.map_data:
                rel = (x - bx, y - by)
                if merged.in_map(rel):
                    continue
                difficulty, seq, actions = map_obj.get((x, y))
                merged.add(rel, difficulty, seq, actions)
            for seq, ((x, y), signals) in vics.items():
                victims[seq] = ((x - bx, y - by), signals)
        return merged, victims

class Explorer(AbstAgent):
    def __init__(self, env, config_file, master, sector, sectors, coordinator):
        super().__init__(env, config_file)
        self.master = master
        self.sector = sector
        self.active_sector = sector
        self.sectors = sectors
        self.coordinator = coordinator
        self.base = tuple(env.dic["BASE"])
        self.x, self.y = self.base
        self.visited = {self.base}
        self.map = Map()
        self.victims = {}
        self.returning = False
        self.finish_at_base = False
        self.waiting_at_base = False
        self.sent = False
        self.task = None
        self.return_history = []
        self.known_difficulty = {self.base: 1.0}
        self.max_obstacle = 2.0
        self._read_extra_config(config_file)
        self.coordinator.base = self.base
        self.coordinator.cost_line = self.COST_LINE
        self.coordinator.cost_diag = getattr(self, "COST_DIAG", 1.5 * self.COST_LINE)
        self.map.add(self.base, 1.0, VS.NO_VICTIM, self.check_walls_and_lim())
        self.coordinator.observe(self.sector, self.base, 1.0, self.check_walls_and_lim())
        self.set_state(VS.ACTIVE)

    def _read_extra_config(self, filename):
        with open(filename, encoding="utf-8") as f:
            for line in f:
                fields = line.split()
                if len(fields) == 2 and fields[0] == "MAX_OBSTACLE":
                    self.max_obstacle = float(fields[1])

    def _step_factor(self, a, b):
        return self.COST_DIAG if (a[0] != b[0] and a[1] != b[1]) else self.COST_LINE

    def _return_cost(self, coord):
        cost = self.coordinator.return_cost_from(coord)
        if not math.isinf(cost):
            return cost
        total, prev = 0.0, coord
        for cell in reversed(self.return_history):
            total += self._step_factor(prev, cell) * self.known_difficulty.get(cell, self.max_obstacle)
            prev = cell
        return total

    def _record_walls(self, actions):
        w = self.get_env().dic["GRID_WIDTH"]
        h = self.get_env().dic["GRID_HEIGHT"]
        for dx, dy, index in DIRECTIONS:
            if actions[index] not in (VS.WALL, VS.END):
                continue
            q = (self.x + dx, self.y + dy)
            if 0 <= q[0] < w and 0 <= q[1] < h:
                self.map.add(q, VS.OBST_WALL, VS.NO_VICTIM, [VS.UNK] * 8)

    def _finish(self):
        if not self.sent:
            self.coordinator.release(self.sector, self.task["target"] if self.task else None)
            self.coordinator.parked.discard(self.sector)
            self.coordinator.finished.add(self.sector)
            self.master.merge_maps(self.NAME, self.map, self.victims)
            # self.coordinator.submit(self.sector, self.map, self.victims)
            self.sent = True
        return False

    def _start_return(self, finish=False):
        if self.task:
            self.coordinator.release(self.sector, self.task["target"])
            self.task = None
        if finish:
            self.finish_at_base = True
        self.returning = True

    def deliberate(self):
        if self.returning:
            here = (self.x, self.y)
            if here == self.base:
                if self.finish_at_base:
                    return self._finish()
                self.returning = False
                self.waiting_at_base = True
                self.coordinator.parked.add(self.sector)
                return True
            nxt = self.coordinator.return_step_from(here)
            if nxt is None and self.return_history:
                nxt = self.return_history[-1]
            if nxt is None:
                return False
            result = self.walk(nxt[0] - self.x, nxt[1] - self.y)
            if result == VS.EXECUTED:
                self.x, self.y = nxt
                if self.return_history and self.return_history[-1] == nxt:
                    self.return_history.pop()
                if (self.x, self.y) == self.base:
                    self.return_history.clear()
                    if self.finish_at_base:
                        return self._finish()
                    self.returning = False
                    self.waiting_at_base = True
                    self.coordinator.parked.add(self.sector)
                return True
            return False

        if self.waiting_at_base:
            if self.coordinator.closing:
                return self._finish()
            self.task = self.coordinator.next_frontier(
                self.sector, (self.x, self.y), self.COST_LINE,
                sector=self.active_sector)
            if self.task:
                self.waiting_at_base = False
                self.coordinator.parked.discard(self.sector)
            elif (self.coordinator.all_parked()
                  and not self.coordinator.has_any_frontier(self.base)):
                self.coordinator.closing = True
                return self._finish()
            else:
                return True

        here = (self.x, self.y)
        actions = self.check_walls_and_lim()
        self._record_walls(actions)
        self.coordinator.observe(self.sector, here, self.known_difficulty.get(here, 1.0), actions)

        if self.task and (self.task["target"] in self.coordinator.visited
                          or self.coordinator.claims.get(self.task["target"]) != self.sector):
            self.coordinator.release(self.sector, self.task["target"])
            self.task = None

        if self.task is None:
            self.task = self.coordinator.next_frontier(
                self.sector, here, self.COST_LINE,
                sector=self.active_sector)
            if self.task is None:
                self._start_return(finish=False)
                return True

        target = self.task["target"]
        if here == self.task["parent"]:
            dx, dy = target[0] - self.x, target[1] - self.y
            result = self._move_to(target, dx, dy, unexplored=True)
            if result:
                self.coordinator.release(self.sector, target)
                self.task = None
            return True

        route = self.task["route"]
        if not route:
            self.coordinator.release(self.sector, target)
            self.task = None
            return True
        step = route[0]
        result = self._move_to(step, step[0] - self.x, step[1] - self.y,
                               unexplored=step not in self.coordinator.known_free)
        if result:
            self.task["route"] = route[1:]
        return True

    def _move_to(self, target, dx, dy, unexplored):
        current = (self.x, self.y)
        factor = self._step_factor(current, target)
        destination_difficulty = (self.max_obstacle if unexplored else
                                  self.coordinator.known_free.get(target, self.max_obstacle))
        ret_from_target = self.coordinator.return_cost_from(target)
        if math.isinf(ret_from_target):
            curr_diff = self.coordinator.known_free.get(current, self.known_difficulty.get(current, self.max_obstacle))
            ret_from_target = self._return_cost(current) + factor * curr_diff
        needed = factor * destination_difficulty + ret_from_target + 0.05
        if unexplored:
            needed += self.COST_READ
        if self.get_rtime() <= needed:
            self._start_return(finish=True)
            return False

        before = self.get_rtime()
        result = self.walk(dx, dy)
        if result != VS.EXECUTED:
            self._start_return(finish=True)
            return False
        if target in self.return_history:
            self.return_history = self.return_history[:self.return_history.index(target)]
        else:
            self.return_history.append(current)
        self.x, self.y = target
        difficulty = max(0.01, (before - self.get_rtime()) / factor)
        self.known_difficulty[target] = difficulty

        if unexplored:
            self.active_sector = self.task.get("sector", self.active_sector)
            seq = self.check_for_victim()
            signals = self.read_vital_signals() if seq != VS.NO_VICTIM else None
            actions = self.check_walls_and_lim()
            self.map.add(target, difficulty, seq, actions, signals)
            if seq != VS.NO_VICTIM:
                self.victims[seq] = (target, signals)
        else:
            actions = self.check_walls_and_lim()
        self.coordinator.observe(self.sector, target, difficulty, actions)
        if not self.map.in_map(target):
            self.map.add(target, difficulty, VS.NO_VICTIM, actions)
        self.visited.add(target)
        return True