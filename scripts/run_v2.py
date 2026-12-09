from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bosch_etch.v2 import run
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Run V2 without changing V1 artifacts')
    parser.add_argument('--step',type=int,choices=range(14,23))
    args=parser.parse_args()
    run(args.step)
