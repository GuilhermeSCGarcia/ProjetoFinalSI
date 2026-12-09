"""Agente explorador online com setores radiais e busca DFS."""
import math

from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map

CARDINAL = [(0, -1, 0), (1, 0, 2), (0, 1, 4), (-1, 0, 6)]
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
    """Compartilha observações e distribui fronteiras ainda não exploradas."""
    def __init__(self, sectors):
        self.sectors = sectors
        self.count = len(sectors)
        self.visited = set()
        self.blocked = set()
        self.known_free = {}
        self.actions = {}
        self.coverage = [0] * self.count
        self.claims = {}
        self.parked = set()
        self.closing = False

    def observe(self, agent, coord, difficulty, actions):
        if coord not in self.visited:
            self.visited.add(coord)
            self.coverage[agent] += 1
        self.claims.pop(coord, None)
        self.known_free[coord] = difficulty
        self.actions[coord] = list(actions)
        for dx, dy, idx in CARDINAL:
            q = (coord[0] + dx, coord[1] + dy)
            if actions[idx] == VS.WALL:
                self.blocked.add(q)

    @staticmethod
    def _path(parent, target):
        path = []
        while parent[target] is not None:
            path.append(target)
            target = parent[target]
        return list(reversed(path))

    def _dfs_frontier(self, agent, position, sector, reserve=True):
        """Busca em profundidade no setor e, ao esgotá-lo, tenta uma transferência local."""
        stack = [position]
        parent = {position: None}
        expanded = set()
        while stack:
            cell = stack.pop()
            if cell in expanded:
                continue
            expanded.add(cell)
            actions = self.actions.get(cell, [VS.UNK] * 8)
            known_neighbors = []
            # Desempata vizinhos com uma rotação determinística por agente e
            # posição, sem usar informação do mapa ainda não observado.
            shift = (agent + cell[0] + 2 * cell[1]) % len(CARDINAL)
            directions = CARDINAL[shift:] + CARDINAL[:shift]
            for dx, dy, idx in directions:
                target = (cell[0] + dx, cell[1] + dy)
                if (actions[idx] != VS.CLEAR or target in self.blocked
                        or target in self.claims):
                    continue
                if target not in self.visited:
                    if target in self.sectors[sector]:
                        if reserve:
                            self.claims[target] = agent
                        return {
                            "target": target,
                            "parent": cell,
                            "route": self._path(parent, cell),
                            "sector": sector,
                        }
                    continue
                if (target in self.sectors[sector]
                        and target in self.known_free and target not in parent):
                    known_neighbors.append(target)

            # A pilha preserva a ordem CARDINAL, explorando o primeiro ramo
            # antes de retroceder para os demais.
            for neighbor in reversed(known_neighbors):
                if neighbor not in expanded and neighbor not in parent:
                    parent[neighbor] = cell
                    stack.append(neighbor)

        # Só procura uma transferência depois de esgotar as fronteiras locais.
        average_coverage = sum(self.coverage) / self.count
        if self.coverage[agent] >= average_coverage:
            return None

        candidates = []
        transfer_stack = [position]
        transfer_parent = {position: None}
        transfer_expanded = set()
        while transfer_stack:
            cell = transfer_stack.pop()
            if cell in transfer_expanded:
                continue
            transfer_expanded.add(cell)
            actions = self.actions.get(cell, [VS.UNK] * 8)
            shift = (agent + cell[0] + 2 * cell[1]) % len(CARDINAL)
            directions = CARDINAL[shift:] + CARDINAL[:shift]
            known_neighbors = []
            for dx, dy, idx in directions:
                target = (cell[0] + dx, cell[1] + dy)
                if (actions[idx] != VS.CLEAR or target in self.blocked):
                    continue

                if target in self.visited:
                    if target in self.known_free and target not in transfer_parent:
                        known_neighbors.append(target)
                    continue

                if target in self.claims:
                    continue
                route = self._path(transfer_parent, cell)
                if target in self.sectors[sector]:
                    # O setor próprio pode ter uma parte separada por um
                    # corredor conhecido que pertence a outro setor.
                    candidates.append(((0, 0, len(route), target), target,
                                       cell, route, True))
                    continue

                owners = [i for i, area in enumerate(self.sectors)
                          if i != sector and target in area]
                if not owners:
                    continue
                donor = max(owners, key=lambda i: (self.coverage[i], -i))
                candidates.append(((1, -self.coverage[donor], len(route), target),
                                   target, cell, route, False))

            for neighbor in reversed(known_neighbors):
                if neighbor not in transfer_expanded and neighbor not in transfer_parent:
                    transfer_parent[neighbor] = cell
                    transfer_stack.append(neighbor)

        if not candidates:
            return None
        _, target, parent_cell, route, target_is_local = min(candidates)
        if reserve:
            # O corredor conhecido passa a integrar também a área dinâmica do
            # agente. A fronteira nova é transferida para evitar dupla posse.
            self.sectors[sector].update(route)
            if not target_is_local:
                for area_id, area in enumerate(self.sectors):
                    if area_id != sector:
                        area.discard(target)
            self.sectors[sector].add(target)
            self.claims[target] = agent
        return {"target": target, "parent": parent_cell, "route": route,
                "sector": sector}

    def next_frontier(self, agent, position, cost_line=1.0, sector=None, reserve=True):
        """Escolhe somente fronteiras do setor ativo usando DFS online."""
        sector = agent if sector is None else sector
        return self._dfs_frontier(agent, position, sector, reserve)

    def has_any_frontier(self, position):
        return any(self.next_frontier(agent, position, sector=agent, reserve=False) is not None
                   for agent in range(self.count))

    def release(self, agent, target):
        if target is not None and self.claims.get(target) == agent:
            del self.claims[target]

    def all_parked(self):
        return len(self.parked) == self.count and not self.claims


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
        self.path = [self.base]
        self.visited = {self.base}
        self.map = Map()
        self.victims = {}
        self.returning = False
        self.waiting_at_base = False
        self.sent = False
        self.task = None
        self.return_history = []
        self.known_difficulty = {self.base: 1.0}
        self.max_obstacle = 2.0
        self._read_extra_config(config_file)
        self.map.add(self.base, 1.0, VS.NO_VICTIM, self.check_walls_and_lim())
        self.coordinator.observe(self.sector, self.base, 1.0, self.check_walls_and_lim())
        self.set_state(VS.ACTIVE)

    def _read_extra_config(self, filename):
        with open(filename, encoding="utf-8") as f:
            for line in f:
                fields = line.split()
                if len(fields) == 2 and fields[0] == "MAX_OBSTACLE":
                    self.max_obstacle = float(fields[1])

    def _return_cost(self):
        return sum(self.COST_LINE * self.known_difficulty.get(cell, self.max_obstacle)
                   for cell in reversed(self.return_history))

    def _record_walls(self, actions):
        for dx, dy, index in CARDINAL:
            if actions[index] not in (VS.WALL, VS.END):
                continue
            q = (self.x + dx, self.y + dy)
            if (0 <= q[0] < self.get_env().dic["GRID_WIDTH"]
                    and 0 <= q[1] < self.get_env().dic["GRID_HEIGHT"]
                    and q in self.sectors[self.sector]):
                self.map.add(q, VS.OBST_WALL, VS.NO_VICTIM, [VS.UNK] * 8)

    def _finish(self):
        if not self.sent:
            self.coordinator.release(self.sector, self.task["target"] if self.task else None)
            self.coordinator.parked.discard(self.sector)
            self.master.merge_maps(self.NAME, self.map, self.victims)
            self.sent = True
        return False

    def deliberate(self):
        if self.returning:
            if not self.return_history:
                self.returning = False
                self.waiting_at_base = True
                self.coordinator.parked.add(self.sector)
                if self.task:
                    self.coordinator.release(self.sector, self.task.get("target"))
                    self.task = None
                return True
            parent = self.return_history[-1]
            result = self.walk(parent[0] - self.x, parent[1] - self.y)
            if result == VS.EXECUTED:
                self.x, self.y = parent
                self.return_history.pop()
                if not self.return_history:
                    return self._finish()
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
                self.returning = True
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
        destination_difficulty = (self.max_obstacle if unexplored else
                                  self.coordinator.known_free.get(target, self.max_obstacle))
        reverse_cost = self.COST_LINE * self.known_difficulty.get(current, self.max_obstacle)
        needed = self._return_cost() + reverse_cost + self.COST_LINE * destination_difficulty
        if unexplored:
            needed += self.COST_READ
        if self.get_rtime() <= needed:
            self.returning = True
            return False

        before = self.get_rtime()
        result = self.walk(dx, dy)
        if result != VS.EXECUTED:
            self.returning = True
            return False
        if target in self.return_history:
            self.return_history = self.return_history[:self.return_history.index(target)]
        else:
            self.return_history.append(current)
        self.x, self.y = target
        difficulty = max(0.01, (before - self.get_rtime()) / self.COST_LINE)
        self.known_difficulty[target] = difficulty

        if unexplored:
            self.active_sector = self.task.get("sector", self.active_sector)
            seq = self.check_for_victim()
            signals = self.read_vital_signals() if seq != VS.NO_VICTIM else None
            self.map.add(target, difficulty, seq, self.check_walls_and_lim(), signals)
            if seq != VS.NO_VICTIM:
                self.victims[seq] = (target, signals)
        actions = self.check_walls_and_lim()
        self.coordinator.observe(self.sector, target, difficulty, actions)
        if not self.map.in_map(target):
            self.map.add(target, difficulty, VS.NO_VICTIM, actions)
        self.visited.add(target)
        return True
