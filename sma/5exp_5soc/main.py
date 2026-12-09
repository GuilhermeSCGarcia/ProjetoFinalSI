"""Ponto de entrada do cenário VictSim3 com cinco exploradores e um mestre."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "maps"))

from vs.environment import Env
from explorer import Explorer, ExplorationCoordinator, balanced_sectors
from rescuer import Rescuer
from plot_exploration_maps import plot_maps_from_objects


def read_param(lines, key, default=None, cast=float):
    """Lê 'CHAVE valor' do arquivo de configuração; usa default se ausente."""
    for line in lines:
        fields = line.split()
        if len(fields) == 2 and fields[0] == key:
            return cast(fields[1])
    return default


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["relaxada", "restrita"], default="relaxada")
    parser.add_argument("--foreign-penalty", type=float, default=None,
                        help="custo artificial (> 100) cobrado a cada saída do setor próprio")
    args = parser.parse_args()
    profile = args.profile
    env_dir = ROOT / "datasets" / "env" / "75x75_410v"
    victims_dir = ROOT / "datasets" / "vict" / "410v"
    config_dir = Path(__file__).resolve().parent / "config_ag_5" / profile
    maps_dir = ROOT / "maps"
    maps_dir.mkdir(exist_ok=True)
    names = [f"EXP_{i}" for i in range(1, 6)]
    env = Env(str(victims_dir), str(env_dir))
    rescuers = [Rescuer(env, str(config_dir / f"rescuer_{i}.txt"), maps_dir,
                        expected=names if i == 1 else None)
                for i in range(1, 6)]
    master = rescuers[0]
    master.set_rescuers(rescuers)

    cfg = (config_dir / "explorer_1.txt").read_text(encoding="utf-8").splitlines()
    overlap = read_param(cfg, "OVERLAP")
    # Penalidade opcional (arquivo de config ou linha de comando). Deve ser
    # maior que o custo de uma célula intransponível (100).
    foreign_penalty = (args.foreign_penalty if args.foreign_penalty is not None
                       else read_param(cfg, "FOREIGN_PENALTY", 1000.0))

    sectors = balanced_sectors(env.dic["GRID_WIDTH"], env.dic["GRID_HEIGHT"],
                               tuple(env.dic["BASE"]), len(names), overlap)
    coordinator = ExplorationCoordinator(sectors, foreign_penalty)
    explorers = []
    for i, name in enumerate(names, 1):
        explorers.append(Explorer(env, str(config_dir / f"explorer_{i}.txt"),
                                  master, i - 1, sectors, coordinator))
    env.run()
    print(f"Células visitadas: {len(coordinator.visited)} | por explorador: {coordinator.coverage}")
    if master.map is not None:
        plot_maps_from_objects(
            [explorer.map for explorer in explorers] + [master.map],
            tuple(env.dic["BASE"]),
            maps_dir / f"mapas_exploracao_{profile}.png",
            profile,
            sectors=sectors,
        )


if __name__ == "__main__":
    main()