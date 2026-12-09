"""Plota os cinco mapas parciais e a consolidação mais recente."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


MAPS_DIR = Path(__file__).resolve().parent
FILES = [MAPS_DIR / f"map_agent_{i}.csv" for i in range(1, 6)] + [MAPS_DIR / "map.csv"]
TITLES = [f"Explorador {i}" for i in range(1, 6)] + ["Mapa consolidado"]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _rows_from_map(map_obj, base):
    bx, by = base
    return [
        {"x_rel": x - bx, "y_rel": y - by,
         "obst": cell["obst"], "id": cell["id"]}
        for (x, y), cell in map_obj.map_data.items()
    ]


def plot_maps(rows_by_file, titles, output, figure_title, sectors_by_map=None):
    all_rows = [row for rows in rows_by_file for row in rows]
    xs = [int(r["x_rel"]) for r in all_rows]
    ys = [int(r["y_rel"]) for r in all_rows]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    width, height = xmax - xmin + 1, ymax - ymin + 1

    cmap = LinearSegmentedColormap.from_list(
        "terrain_difficulty", ["#d9f0e8", "#f3d27a", "#e76f51"]
    ).copy()
    cmap.set_bad("#e5e9ee")       # célula ainda não observada
    cmap.set_under("#171a20")    # parede, codificada abaixo de zero

    fig = plt.figure(figsize=(16, 10))
    grid_spec = fig.add_gridspec(
        2, 4, width_ratios=[1, 1, 1, .055],
        left=.06, right=.96, bottom=.13, top=.91, wspace=.34, hspace=.28
    )
    axes = np.array([[fig.add_subplot(grid_spec[r, c]) for c in range(3)] for r in range(2)])
    for panel_index, (ax, rows, title) in enumerate(zip(axes.flat, rows_by_file, TITLES)):
        grid = np.full((height, width), np.nan)
        victims_x, victims_y = [], []
        observed = 0
        for row in rows:
            x, y = int(row["x_rel"]), int(row["y_rel"])
            difficulty = float(row["obst"])
            grid[y - ymin, x - xmin] = -1 if difficulty >= 100 else difficulty
            observed += 1
            if int(row.get("id", -1)) != -1:
                victims_x.append(x)
                victims_y.append(y)

        im = ax.imshow(
            grid, origin="lower", extent=(xmin - .5, xmax + .5, ymin - .5, ymax + .5),
            cmap=cmap, vmin=0, vmax=2, interpolation="nearest", aspect="equal"
        )
        ax.invert_yaxis()
        if sectors_by_map and panel_index < len(sectors_by_map):
            sector_cells = sectors_by_map[panel_index]
            if sector_cells:
                mask = np.zeros((height, width), dtype=float)
                for x, y in sector_cells:
                    ix, iy = x - xmin, y - ymin
                    if 0 <= ix < width and 0 <= iy < height:
                        mask[iy, ix] = 1
                ax.contour(
                    mask, levels=[.5], origin="lower",
                    extent=(xmin - .5, xmax + .5, ymin - .5, ymax + .5),
                    colors="#354052", linewidths=.7, linestyles="dashed",
                )
        if victims_x:
            ax.scatter(victims_x, victims_y, s=12, marker="o", c="#b00020",
                       edgecolors="white", linewidths=.35, zorder=3)
        ax.scatter([0], [0], s=58, marker="D", c="#00a6c7",
                   edgecolors="white", linewidths=.6, zorder=4)
        ax.set_title(f"{title} · {observed} células · {len(victims_x)} vítimas")
        ax.set_xlabel("x relativo à base")
        ax.set_ylabel("y relativo à base")
        ax.set_xlim(xmin - .5, xmax + .5)
        ax.set_ylim(ymax + .5, ymin - .5)
        ax.set_xticks(np.arange(xmin, xmax + 1, 10))
        ax.set_yticks(np.arange(ymin, ymax + 1, 10))
        ax.grid(color="#68717d", alpha=.22, linewidth=.35)

    colorbar = fig.colorbar(im, cax=fig.add_subplot(grid_spec[:, 3]))
    colorbar.set_label("Dificuldade do terreno")
    legend = [
        Patch(facecolor="#e5e9ee", label="Não observada"),
        Patch(facecolor="#171a20", label="Parede"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#b00020",
               markeredgecolor="white", label="Vítima"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#00a6c7",
               markeredgecolor="white", label="Base"),
        Line2D([0], [0], color="#354052", linestyle="--",
               label="Limite do setor (com sobreposição)"),
    ]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.48, .025),
               ncol=4, frameon=False)
    fig.suptitle(figure_title, y=.97, fontsize=15)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    print(output)
    plt.close(fig)
    return output


def plot_maps_from_objects(map_objects, base, output, profile, sectors=None):
    rows_by_map = [_rows_from_map(map_obj, base) for map_obj in map_objects]
    titles = [f"Explorador {i}" for i in range(1, 6)] + ["Mapa consolidado"]
    sectors_by_map = None
    if sectors is not None:
        bx, by = base
        sectors_by_map = [
            {(x - bx, y - by) for x, y in sector}
            for sector in sectors
        ] + [None]
    return plot_maps(
        rows_by_map, titles, output,
        f"Exploração do ambiente · perfil {profile}: mapas parciais e consolidação",
        sectors_by_map,
    )


def main():
    rows_by_file = [read_csv(path) for path in FILES]
    plot_maps(
        rows_by_file, TITLES, MAPS_DIR / "mapas_exploracao.png",
        "Exploração do ambiente: mapas parciais e consolidação",
    )


if __name__ == "__main__":
    main()
