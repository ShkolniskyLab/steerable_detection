from pathlib import Path
import argparse,gzip,os,tempfile
DATA_ROOT=Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT=DATA_ROOT/'figures'/'paper'
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'duck_fish_paper_mpl'))

def paths(description):
    parser=argparse.ArgumentParser(description=description)
    parser.add_argument('--source',type=Path,default=DATA_ROOT,
        help='Completed study directory (default: duck_fish)')
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();source=args.source.resolve();output=args.output_dir.resolve()
    output.mkdir(parents=True,exist_ok=True)
    return source,output

def require_inputs(source,names):
    missing=[name for name in names if not resolve_csv(source/name).is_file()]
    if missing:
        raise SystemExit('Missing saved figure inputs under '+str(source)+':\n  '+
            '\n  '.join(missing)+'\nRun the experiment and aggregation, or set --source to a completed study.')

def resolve_csv(path):
    path=Path(path)
    if path.exists():return path
    if path.suffix=='.csv' and path.with_suffix('.csv.gz').exists():return path.with_suffix('.csv.gz')
    return path

def open_csv(path):
    path=resolve_csv(path)
    return gzip.open(path,'rt',newline='') if path.suffix=='.gz' else path.open(newline='')
