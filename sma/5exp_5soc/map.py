"""Mapa observado, mesclavel e exportavel no formato CSV do projeto."""
import csv

from vs.constants import VS
from victim_models import predict_victim

CSV_FIELDS = ["x_rel", "y_rel", "obst", "id", "idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim", "gcs", "avpu", "tri", "sobr"]
SIGNAL_FIELDS = CSV_FIELDS[4:16]


class Map:
    def __init__(self):
        self.map_data = {}

    def add(self, coord, difficulty, victim_seq, actions, signals=None):
        self.map_data[coord] = {
            "obst": float(difficulty),
            "id": int(victim_seq),
            "actions": list(actions),
            "signals": signals,
        }

    def get(self, coord):
        return self.map_data.get(coord)

    def in_map(self, coord):
        return coord in self.map_data

    def merge(self, other):
        for coord, incoming in other.map_data.items():
            current = self.map_data.get(coord)
            if current is None:
                self.map_data[coord] = {**incoming, "actions": list(incoming["actions"])}
                continue
            merged = {**current}
            if incoming["obst"] == VS.OBST_WALL or current["obst"] == VS.OBST_WALL:
                merged["obst"] = VS.OBST_WALL
            else:
                # Em caso de divergência, adota a dificuldade mais conservadora.
                merged["obst"] = max(current["obst"], incoming["obst"])
            if current["id"] == VS.NO_VICTIM and incoming["id"] != VS.NO_VICTIM:
                merged["id"] = incoming["id"]
            merged["signals"] = self._merge_signals(current.get("signals"), incoming.get("signals"))
            merged["actions"] = self._merge_actions(current["actions"], incoming["actions"])
            self.map_data[coord] = merged

    @staticmethod
    def _merge_signals(a, b):
        if not a: return b
        if not b: return a
        return [x if x not in (None, -1, VS.NO_VICTIM) else y for x, y in zip(a, b)]

    @staticmethod
    def _merge_actions(a, b):
        result = []
        for x, y in zip(a, b):
            if x == VS.UNK: result.append(y)
            elif y == VS.UNK or x == y: result.append(x)
            elif VS.WALL in (x, y): result.append(VS.WALL)
            elif VS.END in (x, y): result.append(VS.END)
            else: result.append(x)
        return result

    def to_csv(self, path, base):
        bx, by = base
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for (x, y), cell in sorted(self.map_data.items()):
                signals = cell.get("signals")
                values = dict.fromkeys(SIGNAL_FIELDS, -1)
                if isinstance(signals, (list, tuple)) and len(signals) > len(SIGNAL_FIELDS):
                    values.update(zip(SIGNAL_FIELDS, signals[1:]))
                tri, sobr = -1, -1
                if cell["id"] != VS.NO_VICTIM and signals is not None:
                    tri, sobr = predict_victim(signals)
                writer.writerow({"x_rel": x - bx, "y_rel": y - by,
                                 "obst": cell["obst"], "id": cell["id"],
                                 **values, "tri": tri, "sobr": sobr})
