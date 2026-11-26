from pathlib import Path
import subprocess,sys
from _common import paths

def main():
    source,output=paths(__doc__);here=Path(__file__).resolve().parent
    for name in ['plot_bh_performance.py','plot_bh_Sstar.py','plot_bonferroni_Sstar.py',
                 'plot_panels.py','plot_projections.py','plot_scene_detections.py']:
        result=subprocess.run([sys.executable,str(here/name),'--source',str(source),'--output-dir',str(output)])
        if result.returncode:raise SystemExit(result.returncode)

if __name__=='__main__':main()
