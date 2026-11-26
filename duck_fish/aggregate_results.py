from pathlib import Path
import argparse
import csv
import itertools
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
FIELDS = ['replicate', 'scenario', 'SNR', 'sigma', 'dimension', 'rule',
          'candidate_count', 'k', 'p_cutoff', 'step_threshold', 'R', 'V',
          'recovered', 'power', 'FDP', 'FWER_indicator']
METRICS = {'Power': 'power', 'FDR': 'FDP', 'FWER': 'FWER_indicator'}


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(source, config):
    conditions = list(itertools.product(config['snr_values'], config['dimensions'],
                                        ['BH', 'Bonferroni']))
    rows = []
    groups = {condition: [] for condition in conditions}
    for replicate in range(config['replicates']):
        folder = source / 'evaluation/checkpoints' / f'rep{replicate:04d}'
        if not (folder / 'DONE.json').is_file():
            raise RuntimeError(f'Missing completed repetition {replicate}')
        metadata = json.loads((folder / 'metadata.json').read_text())
        assert metadata['replicate'] == replicate
        records = metadata['rows']
        assert len(records) == len(conditions)
        seen = set()
        for record in records:
            condition = (record['SNR'], record['dimension'], record['rule'])
            assert condition in groups and condition not in seen
            assert record['replicate'] == replicate and record['scenario'] == 'variable'
            assert record['power'] == record['recovered'] / config['N']
            assert record['FDP'] == record['V'] / max(record['R'], 1)
            assert record['FWER_indicator'] == int(record['V'] > 0)
            assert 0 <= record['V'] <= record['R'] <= record['candidate_count']
            row = {field: record[field] for field in FIELDS}
            rows.append(row)
            groups[condition].append(row)
            seen.add(condition)
        assert seen == set(conditions)
    summary = []
    for (snr, dimension, rule), group in groups.items():
        assert len(group) == config['replicates']
        for metric, field in METRICS.items():
            summary.append(dict(scenario='variable', SNR=snr, dimension=dimension,
                                rule=rule, metric=metric, n_images=len(group),
                                estimate=float(np.mean([row[field] for row in group]))))
    return rows, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    config = json.loads((source / 'config.json').read_text())
    rows, summary = collect(source, config)
    output = args.output_dir or source / 'tables'
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'per_image_results.csv', rows)
    write_csv(output / 'results_summary.csv', summary)
    print(f'{len(rows)} image records; {len(summary)} summary records in {output}')


if __name__ == '__main__':
    main()
