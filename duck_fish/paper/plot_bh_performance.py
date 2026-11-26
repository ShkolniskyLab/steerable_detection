from pathlib import Path
from _common import paths, resolve_csv, open_csv, require_inputs, DATA_ROOT, DEFAULT_OUTPUT
import csv
import hashlib
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, FormatStrFormatter

OUT = DEFAULT_OUTPUT
STUDY = DATA_ROOT
DIMENSIONS = [7, 19, 31, 123]
COLORS = {7: "#2069a6", 19: "#29834a", 31: "#8b5ca6", 123: "#d87523"}
MARKERS = {7: "o", 19: "^", 31: "D", 123: "s"}
LINESTYLES = {7: "-", 19: ":", 31: "-.", 123: "--"}
LABELS = {7: r"$\mathcal{S}^\star\;(\dim=7)$", 19: r"$\dim=19$",
          31: r"$\dim=31$", 123: r"$\mathcal{S}\;(\dim=123)$"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    global STUDY, OUT
    STUDY, OUT = paths(__doc__)
    require_inputs(STUDY, ['config.json', 'tables/results_summary.csv'])
    config_path = STUDY / "config.json"
    table_path = resolve_csv(STUDY / "tables/results_summary.csv")
    inputs = {str(p): sha(p) for p in [config_path, table_path]}
    cfg = json.loads(config_path.read_text())
    assert cfg["replicates"] == 500
    assert cfg["delta"] == 20
    assert cfg["dimensions"] == DIMENSIONS and cfg["selected_dimension"] == 7
    snrs = cfg["snr_values"]
    assert snrs == [.01, .015, .02, .05, .075, .1, .2]
    with open_csv(table_path) as stream:
        table = list(csv.DictReader(stream))
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 8,
        "ytick.labelsize": 9, "legend.fontsize": 9, "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True, "pdf.fonttype": 42,
        "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=(159.2/25.4, 72/25.4))
    fig.subplots_adjust(left=.095, right=.985, bottom=.34, top=.965, wspace=.32)
    records = []
    for ax, metric in zip(axes, ["Power", "FDR"]):
        for dimension in DIMENSIONS:
            rows = []
            for snr in snrs:
                found = [r for r in table if r["scenario"] == "variable" and
                         int(r["dimension"]) == dimension and r["rule"] == "BH" and
                         r["metric"] == metric and float(r["SNR"]) == snr]
                assert len(found) == 1 and int(found[0]["n_images"]) == 500
                rows.append(found[0])
            mean = np.array([float(r["estimate"]) for r in rows])
            ax.plot(snrs, mean,
                        color=COLORS[dimension], marker=MARKERS[dimension],
                        ls=LINESTYLES[dimension], lw=1.05, ms=4, mfc="white", mew=.7,
                        clip_on=False, label=LABELS[dimension])
            for j, snr in enumerate(snrs):
                records.append(dict(SNR=snr, dimension=dimension, rule="BH", metric=metric,
                                    n_images=500, strict_matching_radius=10,
                                    estimate=float(mean[j])))
        ax.set_xscale("log")
        ax.set_xlim(min(snrs)/1.1, max(snrs)*1.12)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.xaxis.set_major_locator(FixedLocator(snrs))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{s:g}" for s in snrs]))
        ax.xaxis.set_minor_locator(NullLocator())
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
        ax.set_xlabel("SNR", labelpad=4)
        ax.set_ylabel(metric, labelpad=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3, pad=2)
        if metric == "FDR":
            ax.axhline(cfg["alpha"], c=".45", lw=.75, ls=(0, (4, 3)), zorder=0)
        assert not ax.get_title() and ax.get_legend() is None
    handles, labels = axes[0].get_legend_handles_labels()
    assert labels == [LABELS[d] for d in DIMENSIONS]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.53, .015),
               ncol=4, frameon=False, columnspacing=1.2, handlelength=2, handletextpad=.6)
    assert len(fig.legends) == 1 and fig._suptitle is None
    exports = []
    for extension in ["pdf", "png"]:
        path = OUT / f"bh_performance.{extension}"
        fig.savefig(path, dpi=600, facecolor="white")
        exports.append(path.name)
    plt.close(fig)
    with (OUT / "bh_performance_plot_data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    assert inputs == {p: sha(Path(p)) for p in inputs}
    print("\n".join(exports))


if __name__ == "__main__":
    main()
