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
from matplotlib.transforms import Bbox

OUT = DEFAULT_OUTPUT
STUDY = DATA_ROOT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    global STUDY, OUT
    STUDY, OUT = paths(__doc__)
    require_inputs(STUDY, ['config.json', 'tables/results_summary.csv', 'tables/per_image_results.csv'])
    config_path = STUDY / "config.json"
    table_path = resolve_csv(STUDY / "tables/results_summary.csv")
    inputs = {str(p): sha(p) for p in (config_path, table_path)}
    cfg = json.loads(config_path.read_text())
    assert cfg["replicates"] == 500
    assert cfg["selected_dimension"] == 7
    with open_csv(table_path) as f:
        table = list(csv.DictReader(f))
    per_image_path = resolve_csv(STUDY / "tables/per_image_results.csv")
    inputs[str(per_image_path)] = sha(per_image_path)
    with open_csv(per_image_path) as stream:
        per_image = [r for r in csv.DictReader(stream) if r["scenario"] == "variable" and
                     int(r["dimension"]) == 7 and r["rule"] == "Bonferroni"]
    assert len(per_image) == 3500
    assert cfg["delta"] == 20
    bonferroni_p_cutoff = cfg["alpha"] / cfg["M_L"]
    assert cfg["alpha"] == .05 and cfg["M_L"] == 196
    assert all(float(r["p_cutoff"]) == bonferroni_p_cutoff and
               float(r["step_threshold"]) == bonferroni_p_cutoff for r in per_image)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 8,
        "ytick.labelsize": 9, "legend.fontsize": 9, "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True, "pdf.fonttype": 42,
        "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    snrs = cfg["snr_values"]
    records = []
    exports = []
    for metric in ("Power", "FWER"):
        rows = []
        for snr in snrs:
            matches = [r for r in table if r["scenario"] == "variable" and
                       int(r["dimension"]) == 7 and r["rule"] == "Bonferroni" and
                       r["metric"] == metric and float(r["SNR"]) == snr]
            assert len(matches) == 1 and int(matches[0]["n_images"]) == 500
            rows.append(matches[0])
        mean = np.array([float(r["estimate"]) for r in rows])
        metric_field = "power" if metric == "Power" else "FWER_indicator"
        for j, snr in enumerate(snrs):
            saved = [r for r in per_image if float(r["SNR"]) == snr]
            assert len(saved) == 500
            np.testing.assert_allclose(np.mean([float(r[metric_field]) for r in saved]),
                                       mean[j], rtol=0, atol=1e-15)
        fig, ax = plt.subplots(figsize=(90 / 25.4, 72 / 25.4))
        fig.subplots_adjust(left=.19, right=.965, bottom=.34, top=.965)
        empirical = ax.plot(snrs, mean,
                    color="#2069a6", marker="o", ls="-", lw=1.05, ms=4,
                    mfc="white", mew=.7, clip_on=False, label=r"$S^\star$ (Bonferroni)")
        handles = [empirical]
        if metric == "FWER":
            reference = ax.axhline(cfg["alpha"], c=".45", lw=.75, ls=(0, (4, 3)),
                                   zorder=0, label=r"$\alpha=0.05$")
            handles.append(reference)
            ax.set_ylim(0, 1)
            ax.set_yticks(np.linspace(0, 1, 6))
        else:
            ax.set_ylim(0, 1)
            ax.set_yticks(np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.set_xscale("log")
        ax.set_xlim(min(snrs)/1.1, max(snrs)*1.12)
        ax.xaxis.set_major_locator(FixedLocator(snrs))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{s:g}" for s in snrs]))
        ax.xaxis.set_minor_locator(NullLocator())
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
        ax.set_xlabel("SNR", labelpad=4)
        ax.set_ylabel(metric, labelpad=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3, pad=2)
        assert not fig.legends and ax.get_legend() is None
        assert not ax.get_title()
        name = f"bonferroni_{metric.lower()}_Sstar"
        for extension in ("pdf", "png"):
            path = OUT / f"{name}.{extension}"
            fig.savefig(path, dpi=600, facecolor="white", pad_inches=0,
                        bbox_inches=Bbox.from_extents(0, 10/25.4, 90/25.4, 72/25.4))
            exports.append(path.name)
        plt.close(fig)
        for j, snr in enumerate(snrs):
            records.append(dict(SNR=snr, dimension=7, rule="Bonferroni", metric=metric,
                                n_images=500, estimate=float(mean[j])))
    with (OUT / "bonferroni_Sstar_plot_data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    assert inputs == {path: sha(Path(path)) for path in inputs}
    print("\n".join(exports))


if __name__ == "__main__":
    main()
