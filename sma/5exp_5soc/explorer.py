"""Agente explorador online com setores radiais, DFS local e contorno por outros setores."""
import heapq
import math

from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map

# (dx, dy, índice em check_walls_and_lim): cima, cima-dir, dir, baixo-dir, baixo, baixo-esq, esq, cima-esq
DIRECTIONS = [(0, -1, 0), (1, -1, 1), (1, 0, 2), (1, 1, 3),
              (0, 1, 4), (-1, 1, 5), (-1, 0, 6), (-1, -1, 7)]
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
    """Compartilha observações e distribui fronteiras ainda não exploradas.

    Fronteira = célula ainda não visitada, livre segundo uma vizinha visitada.

    Prioridades de escolha:
      0. fronteira do próprio setor. O agente só sai do setor se a rota
         mais barata exigir (contorno), pois sair custa `foreign_penalty`
         (artificial, maior que qualquer rota real dentro da área);
      1. "ponte": o setor ainda tem células potencialmente alcançáveis mas
         nenhuma fronteira própria está ao alcance. Explora uma fronteira de
         outro setor, escolhida por custo real da rota + estimativa octil
         (1 ortogonal, diag_factor diagonal) até a célula pendente mais perto;
      2. "ajuda": setor esgotado; assume a fronteira mais barata dos outros.

    O custo da rota é o custo real: dificuldade da célula de destino, vezes 1
    (ortogonal) ou diag_factor (diagonal). O custo da própria fronteira, ainda
    desconhecido, não entra. A única parcela artificial é a penalidade, paga
    uma vez a cada saída do setor próprio.
    """
    def __init__(self, sectors, foreign_penalty=1000.0, diag_factor=1.5):
        self.sectors = sectors
        self.count = len(sectors)
        self.foreign_penalty = foreign_penalty
        self.diag_factor = diag_factor
        self.width = 1 + max(x for s in sectors for x, _ in s)
        self.height = 1 + max(y for s in sectors for _, y in s)
        self.visited = set()
        self.blocked = set()
        self.known_free = {}
        self.actions = {}
        self.coverage = [0] * self.count
        self.claims = {}
        self.parked = set()
        self.finished = set()
        self.unreachable = {}
        self.closing = False

    def observe(self, agent, coord, difficulty, actions):
        if coord not in self.visited:
            self.visited.add(coord)
            self.coverage[agent] += 1
        self.claims.pop(coord, None)
        self.known_free[coord] = difficulty
        self.actions[coord] = list(actions)
        for dx, dy, idx in DIRECTIONS:
            if actions[idx] == VS.WALL:
                self.blocked.add((coord[0] + dx, coord[1] + dy))

    @staticmethod
    def _path(parent, target):
        path = []
        while parent[target] is not None:
            path.append(target)
            target = parent[target]
        return list(reversed(path))

    def _octile(self, a, b):
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        return min(dx, dy) * self.diag_factor + abs(dx - dy)

    def _potential_region(self):
        """Células ainda possíveis de alcançar: expande das visitadas sem cruzar paredes."""
        seen = set(self.visited)
        stack = list(self.visited)
        while stack:
            x, y = stack.pop()
            for dx, dy, _ in DIRECTIONS:
                q = (x + dx, y + dy)
                if (q in seen or q in self.blocked
                        or not (0 <= q[0] < self.width and 0 <= q[1] < self.height)):
                    continue
                seen.add(q)
                stack.append(q)
        return seen

    def _plan(self, agent, position, sector, reserve=True):
        """Busca de custo uniforme sobre células conhecidas até uma fronteira."""
        own = self.sectors[sector]
        exclude = self.unreachable.get(agent, ())
        dist = {position: 0.0}
        parent = {position: None}
        settled = set()
        heap = [(0.0, 0, position)]
        tie = 0
        best_own = None
        others = []

        while heap:
            d, _, cell = heapq.heappop(heap)
            if cell in settled:
                continue
            settled.add(cell)
            if best_own is not None and d > best_own[0][0]:
                break
            actions = self.actions.get(cell, [VS.UNK] * 8)
            # Rotação determinística por agente e posição para desempatar direções.
            shift = (agent + cell[0] + 2 * cell[1]) % len(DIRECTIONS)
            directions = DIRECTIONS[shift:] + DIRECTIONS[:shift]
            for order, (dx, dy, idx) in enumerate(directions):
                q = (cell[0] + dx, cell[1] + dy)
                if actions[idx] != VS.CLEAR or q in self.blocked:
                    continue
                if q in self.visited:
                    if q in settled:
                        continue
                    step = self.known_free.get(q, 1.0)
                    if dx and dy:
                        step *= self.diag_factor
                    if cell in own and q not in own:
                        step += self.foreign_penalty
                    nd = d + step
                    if nd < dist.get(q, math.inf):
                        dist[q] = nd
                        parent[q] = cell
                        tie += 1
                        heapq.heappush(heap, (nd, tie, q))
                    continue
                if q in self.claims or q in exclude:
                    continue
                if q in own:
                    cand = ((d, order), q, cell)
                    if best_own is None or cand < best_own:
                        best_own = cand
                else:
                    others.append((q, cell, d, order))

        if best_own is not None:
            _, target, parent_cell = best_own
            kind = "own"
        elif others:
            region = self._potential_region()
            pending = [c for c in own if c in region and c not in self.visited]
            best = None
            for q, cell, d, order in others:
                if pending:
                    h = min(self._octile(q, p) for p in pending)
                    cand = ((1, d + h, order), q, cell, "bridge")
                else:
                    cand = ((2, d, order), q, cell, "steal")
                if best is None or cand < best:
                    best = cand
            _, target, parent_cell, kind = best
        else:
            return None

        if reserve:
            if kind == "steal":
                for area_id, area in enumerate(self.sectors):
                    if area_id != sector:
                        area.discard(target)
                own.add(target)
            self.claims[target] = agent
        return {"target": target, "parent": parent_cell,
                "route": self._path(parent, parent_cell),
                "sector": sector, "kind": kind}

    def next_frontier(self, agent, position, cost_line=1.0, sector=None, reserve=True):
        """Escolhe a próxima fronteira (própria, ponte ou ajuda) para o agente."""
        sector = agent if sector is None else sector
        return self._plan(agent, position, sector, reserve)

    def can_close(self, position):
        """True se nenhum agente ativo ainda enxerga fronteira a explorar."""
        return all(self._plan(a, position, a, reserve=False) is None
                   for a in range(self.count) if a not in self.finished)

    def release(self, agent, target):
        if target is not None and self.claims.get(target) == agent:
            del self.claims[target]

    def mark_unreachable(self, agent, target):
        self.unreachable.setdefault(agent, set()).add(target)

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
        self.max_obstacle = 3.0
        self._read_extra_config(config_file)
        cost_diag = getattr(self, "COST_DIAG", 1.5 * self.COST_LINE)
        self.coordinator.diag_factor = cost_diag / self.COST_LINE
        self.map.add(self.base, 1.0, VS.NO_VICTIM, self.check_walls_and_lim())
        self.coordinator.observe(self.sector, self.base, 1.0, self.check_walls_and_lim())
        self.set_state(VS.ACTIVE)

    def _read_extra_config(self, filename):
        with open(filename, encoding="utf-8") as f:
            for line in f:
                fields = line.split()
                if len(fields) == 2 and fields[0] == "MAX_OBSTACLE":
                    self.max_obstacle = float(fields[1])

    def _diff(self, cell):
        """Dificuldade conhecida da célula; pessimista se ainda desconhecida."""
        d = self.known_difficulty.get(cell)
        if d is None:
            d = self.coordinator.known_free.get(cell, self.max_obstacle)
        return d

    def _factor(self, a, b):
        """Custo base do passo: COST_DIAG na diagonal, COST_LINE na ortogonal."""
        diagonal = a[0] != b[0] and a[1] != b[1]
        return self.COST_DIAG if diagonal else self.COST_LINE

    def _step_cost(self, a, b):
        return self._factor(a, b) * self._diff(b)

    def _return_cost(self, start):
        cost, prev = 0.0, start
        for cell in reversed(self.return_history):
            cost += self._step_cost(prev, cell)
            prev = cell
        return cost

    def _record_walls(self, actions):
        for dx, dy, index in DIRECTIONS:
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
            self.coordinator.finished.add(self.sector)
            self.master.merge_maps(self.NAME, self.map, self.victims)
            # self.coordinator.submit(self.sector, self.map, self.victims)
            self.sent = True
        return False

    def _start_return(self):
        """Libera a fronteira reservada e inicia a volta pelo caminho conhecido."""
        if self.task:
            self.coordinator.release(self.sector, self.task["target"])
            self.task = None
        self.returning = True

    def _park(self):
        """Chegou à base: aguarda novas fronteiras (ou o encerramento geral)."""
        self.returning = False
        self.waiting_at_base = True
        self.coordinator.parked.add(self.sector)
        if self.task:
            self.coordinator.release(self.sector, self.task.get("target"))
            self.task = None

    def deliberate(self):
        if self.returning:
            if not self.return_history:
                self._park()
                return True
            parent = self.return_history[-1]
            result = self.walk(parent[0] - self.x, parent[1] - self.y)
            if result == VS.EXECUTED:
                self.x, self.y = parent
                self.return_history.pop()
                if not self.return_history:
                    self._park()
                return True
            return False

        if self.waiting_at_base:
            if self.coordinator.closing:
                return self._finish()
            minimal = self.COST_DIAG * (1.0 + self.max_obstacle) + self.COST_READ
            if self.get_rtime() <= minimal:
                return self._finish()
            self.task = self.coordinator.next_frontier(
                self.sector, (self.x, self.y), self.COST_LINE,
                sector=self.active_sector)
            if self.task:
                self.waiting_at_base = False
                self.coordinator.parked.discard(self.sector)
            elif (self.coordinator.all_parked()
                  and self.coordinator.can_close(self.base)):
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
                self._start_return()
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
        factor = self._factor(current, target)
        # Custo para chegar, voltar ao ponto atual e seguir o caminho de volta à base.
        needed = (self._return_cost(current) + factor * self._diff(current)
                  + factor * destination_difficulty)
        if unexplored:
            needed += self.COST_READ
        if self.get_rtime() <= needed:
            if self.task:
                self.coordinator.mark_unreachable(self.sector, self.task["target"])
            self._start_return()
            return False

        before = self.get_rtime()
        result = self.walk(dx, dy)
        if result != VS.EXECUTED:
            if result == getattr(VS, "BUMPED", None):
                # Obstáculo inesperado: marca como bloqueado e replaneja.
                self.coordinator.blocked.add(target)
                if self.task:
                    self.coordinator.release(self.sector, self.task["target"])
                    self.task = None
                return False
            self._start_return()
            return False
        if target in self.return_history:
            self.return_history = self.return_history[:self.return_history.index(target)]
        else:
            self.return_history.append(current)
        self.x, self.y = target
        difficulty = max(0.01, (before - self.get_rtime()) / factor)
        self.known_difficulty[target] = difficulty

        if unexplored:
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