"""Export one GitHub repository path for each selected HF model."""
import csv
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from runtime_config import cfg_value, load_runtime_config


def main():
    config = load_runtime_config()
    source = ROOT / Path(cfg_value(config, 'input_csv', 'data/rq0_dataset_construction/selected_models_dataset.csv'))
    output = ROOT / Path(cfg_value(config, 'output_csv', 'data/rq0_dataset_construction/model_repository_associations_148.csv'))
    with source.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({r['model_id'] for r in rows}) == 148
    result = []
    for row in rows:
        value = row['github_repos'].strip()
        path = urlsplit(value).path if '://' in value else value
        parts = path.strip('/').split('/')
        assert len(parts) >= 2, (row['model_id'], value)
        repo = '/'.join(parts[:2]).removesuffix('.git').lower()
        result.append(dict(model_id=row['model_id'], github_repository=repo))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print('Saved', len(result), 'model associations and', len({r['github_repository'] for r in result}), 'distinct GitHub paths.')


if __name__ == '__main__':
    main()
