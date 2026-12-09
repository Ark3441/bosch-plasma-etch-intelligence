from pathlib import Path
import sys
import json
import subprocess
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bosch_etch.v2 import OUT

def main():
    results=[]
    for path in sorted((ROOT/'notebooks').glob('*.ipynb')):
        if not 14<=int(path.name[:2])<=23: continue
        print('Executing',path.name,flush=True)
        notebook=nbformat.read(path,as_version=4)
        NotebookClient(notebook,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
        nbformat.write(notebook,path)
        results.append({'notebook':path.name,'status':'executed','code_cells':sum(c.cell_type=='code' for c in notebook.cells)})
    subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_v2.py','-v'],cwd=ROOT,check=True)
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(ROOT/'app_v2.py')).run(timeout=90)
    assert not app.exception,app.exception
    app.sidebar.selectbox[0].select(2).run(timeout=90)
    assert not app.exception,app.exception
    (OUT/'validation.json').write_text(json.dumps({'notebooks':results,'dashboard':'initial and Lot selection passed','unit_tests':'passed'},indent=2),encoding='utf-8')
if __name__=='__main__': main()
