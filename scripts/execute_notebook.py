"""Execute in a fresh kernel, preserve outputs, and export an HTML reading copy."""
from pathlib import Path
import os,sys,json,subprocess
ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib')
os.environ['IPYTHONDIR']=str(ROOT/'.ipython')
os.environ['JUPYTER_CONFIG_DIR']=str(ROOT/'.jupyter')
os.environ['JUPYTER_PATH']=str(Path(sys.prefix)/'share/jupyter')
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
subprocess.run([sys.executable,'-m','ipykernel','install','--prefix',sys.prefix,'--name','python3'],check=True,stdout=subprocess.DEVNULL)
path=ROOT/'metr_eci_growth.ipynb'
nb=nbformat.read(path,as_version=4)
client=NotebookClient(nb,timeout=1200,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
client.execute()
for c in nb.cells:
    c.metadata.pop('execution',None)
nbformat.validate(nb)
nbformat.write(nb,path)
exporter=HTMLExporter(template_name='lab')
html,_=exporter.from_notebook_node(nb)
css='''<style>body{background:#f6f7f8!important}.jp-Notebook{max-width:1150px;margin:auto;padding:32px 32px 80px;background:white!important}.jp-MarkdownCell{font-size:16px;line-height:1.7}.jp-RenderedHTMLCommon h1{font-size:34px!important;line-height:1.2}.jp-RenderedHTMLCommon h2{font-size:25px!important;margin-top:38px!important}.jp-RenderedHTMLCommon h3{font-size:20px!important}.jp-Cell{margin-bottom:15px}.jp-CodeCell .jp-InputArea{font-size:12px}.jp-OutputArea-output{overflow-x:auto}table{font-variant-numeric:tabular-nums}a{color:#246b8e!important}</style>'''
html=html.replace('</head>',css+'</head>')
(ROOT/'metr_eci_growth.html').write_text(html)
counts={'code_cells':sum(c.cell_type=='code' for c in nb.cells),'outputs':sum(len(c.get('outputs',[])) for c in nb.cells),'figures':len(list((ROOT/'figures').glob('*.png')))}
(ROOT/'results/notebook-execution.json').write_text(json.dumps(counts,indent=2)+'\n')
print(counts)
