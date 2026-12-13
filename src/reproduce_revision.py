"""Run configured RQ0 and RQ3 revision analyses using saved local inputs."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def run(step):
    path = (ROOT / step['script']).resolve()
    if not path.is_relative_to(ROOT / 'src') or path.suffix != '.py':
        raise ValueError('Workflow steps must name a Python script under src/.')
    args = [str(x) for x in step.get('args', [])]
    print('Running ' + step['script'], flush=True)
    subprocess.run([sys.executable, str(path), *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rq', choices=['rq0', 'rq3', 'all'], default='all')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/revision_workflows.yaml')
    parser.add_argument('--full-granger', action='store_true', help='Refit rather than only verify saved Granger tests')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'results/.matplotlib'))
    scopes = ['rq0', 'rq3'] if args.rq == 'all' else [args.rq]
    for scope in scopes:
        print('\n' + scope.upper(), flush=True)
        if scope == 'rq3' and args.full_granger:
            run(dict(script='src/rq3_cross_platform_analysis/run_macro_granger.py', args=['--workers', str(args.workers)]))
        for step in config[scope]:
            run(step)
    print('Finished. No collection, model inference, Git commit or push was performed.')


if __name__ == '__main__':
    main()
