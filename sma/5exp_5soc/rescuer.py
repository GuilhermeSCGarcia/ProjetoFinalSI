"""Agente mestre que reúne e exporta os mapas dos cinco exploradores."""
from pathlib import Path
import random

from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map
from victim_models import predict_victim

##Arquivos necessários para o clustering e o sequenciamento
from clustering_e_atribuicao import executar_clustering, atribuir_clusters
from custo_obstaculos import carregar_mapa_obstaculos_sim
from ag_sequenciador import rodar_ag


class Rescuer(AbstAgent):
    def __init__(self, env, config_file, maps_dir, expected=None):
        super().__init__(env, config_file)
        self.expected = set(expected or [])
        self.received = {}
        self.maps_dir = Path(maps_dir)
        self.map = None
        self.victims = {}
        self.rota = []
        self.rescuers = []
        self.set_state(VS.IDLE)

    def set_rescuers(self, rescuers):
        self.rescuers = list(rescuers)

    def receive_map(self, merged_map, victims, rota=None):
        self.map = merged_map
        self.victims = victims
        self.rota = list(rota) if rota is not None else []
        self.set_state(VS.ACTIVE)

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

        bx,  by =  self.get_env().dic["BASE"]
        vitimas = {}

        #Precisamos converter as informações da vítimas para rodar no algoritmo

        for v_id, (target,signals) in merged_victims.items():
            if isinstance(signals, (list, tuple)) and len(signals) >= 13:
                idade = int(round(float(signals[1])))
                tri,sobr = predict_victim(signals)
                sobr = max(0.0,min(1.0,float(sobr)))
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

        #Fazendo o mapa de obstáculos, nas coordenadas da base
        mapa_obst = carregar_mapa_obstaculos_sim(merged_map,base=(bx,by))

        #Fazendo o clustering
        clusters = executar_clustering(vitimas,n_clusters=5,seed=42)
        socorristas = atribuir_clusters(clusters, vitimas)

        #Fazendo o sequenciamento
        rotas = {}
        for num_soc in range(1,6):
            lista_ids = socorristas[num_soc]["ids"]
            resultado = rodar_ag(lista_ids,vitimas,mapa_obst=mapa_obst,peso_obstaculo=1.0,)
            rota = resultado["rota"]
            rotas[num_soc] = [
                (int(round(vitimas[v_id]["x_rel"])), int(round(vitimas[v_id]["y_rel"])), int(v_id))
                for v_id in rota
            ]

            caminho_txt = self.maps_dir / f"cluster_{num_soc}.txt"
            with open(caminho_txt, mode="w",encoding="utf-8") as f:
                for vim_id in rota:
                    f.write(f"{vim_id}\n")

            print(
                f"SOC_{num_soc} | vitimas={len(rota):3d} | "
                f"dist={resultado['distancia']:6.2f} | "
                f"bloq={resultado['trechos_bloqueados']:2d}"
            )

        return rotas

    def deliberate(self):
        # Ponto de integracao para a futura logica de socorro.
        return False
