"""Build a private notebook and its matching, code-only source archive."""
import hashlib
import json
import zipfile
from pathlib import Path

base = Path(__file__).resolve().parent
root = base.parents[1]
out = base.parent
archive = out / 'HP-engine.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for source in sorted((root/'src/hp_rag').glob('*.py')):
        if source.stem not in {'benchmark','web','cli','evaluation','omnibus','runtime'}:
            z.write(source, 'hp_rag/'+source.name)
    z.write(base/'worker.py','worker.py')

cells = []
def cell(body, md=False):
    if not md:
        compile(body,'<cell>','exec')
    cells.append(dict(cell_type='markdown' if md else 'code',metadata={},source=body.strip().splitlines(True),
                      **({} if md else dict(outputs=[],execution_count=None))))
cell("""# Seven books · private reading room
Select a free T4 runtime and use **Runtime → Run all**. Approve the read-only Drive mount if prompted. Keep this notebook private. Setup checks the copied files and disconnects Drive before starting the models. Each fresh runtime downloads its own software and weights. Questions and conversation history stay inside the temporary runtime.

The final cell contains chat. Use **New conversation** to reset context. If a session expires, reconnect and run all again.""",True)
cell('''import os, sys, hashlib, zipfile, shutil, subprocess, time, json, requests, uuid
from pathlib import Path
from google.colab import drive
from IPython.display import display
import ipywidgets as widgets

work = Path('/content/hp-reading-room')
work.mkdir(exist_ok=True)
os.chdir(work)
def run(*args, **kw):
    subprocess.run(list(map(str,args)),check=True,**kw)
run('nvidia-smi','--query-gpu=name,memory.free','--format=csv')
name='hp_semantic__a9093146867620cead3a'
snapshot=name+'-8057361278370144-2026-12-23-22-11-01.snapshot'
expected={
    snapshot:'494b70f9deedd37118eecb4a25ddd5c2d55cc78c9f4bfd6550f549f2716ac8e7',
    'HP-library.zip':'68c68cbb1bb0b8919214fe3874645ec2d6a1f04af62b6fb3213cdcd9ed489496',
    'HP-engine.zip':'ENGINE_SHA',
}
def valid(path, digest):
    if not path.is_file(): return False
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()==digest
missing=[file for file,digest in expected.items() if not valid(work/file,digest)]
if missing:
    if snapshot in missing and shutil.disk_usage(work).free < 50*10**9:
        raise RuntimeError('Please use a fresh T4 runtime with 50 GB free disk')
    mount=Path('/content/hp-drive')
    drive.mount(str(mount),readonly=True)
    try:
        source=mount/'MyDrive'/'HP RAG Colab'
        for file in missing:
            print('Copying',file,flush=True)
            part=work/(file+'.part')
            shutil.copyfile(source/file,part)
            if not valid(part,expected[file]): raise ValueError('Checksum mismatch for '+file)
            part.replace(work/file)
    finally:
        drive.flush_and_unmount()
for bundle in ['HP-library.zip','HP-engine.zip']:
    with zipfile.ZipFile(bundle) as z: z.extractall(work)
print('All three files verified. Runtime copies ready.')'''.replace('ENGINE_SHA',hashlib.sha256(archive.read_bytes()).hexdigest()))
cell('''# Use an isolated environment so Colab's own packages and widgets stay intact.
os.environ.update(OLLAMA_HOST='127.0.0.1:11434',OLLAMA_NO_CLOUD='1',
    OLLAMA_MODELS=str(work/'weights'),OLLAMA_NUM_PARALLEL='1',
    QDRANT__SERVICE__HOST='127.0.0.1',QDRANT__TELEMETRY_DISABLED='true',
    TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_TELEMETRY='1',USE_TF='0',
    UV_HTTP_TIMEOUT='300',OMP_NUM_THREADS='2')
if not shutil.which('uv'): run(sys.executable,'-m','pip','install','-q','uv')
py=work/'env/bin/python'
if not py.exists(): run('uv','venv','--python','3.12','env')
pip=['uv','pip','install','--python',py]
run(*pip,'torch==2.8.0','--index-url','https://download.pytorch.org/whl/cu126')
run(*pip,'torch==2.8.0','transformers==4.51.3','FlagEmbedding==1.3.5',
    'sentence-transformers==4.1.0','peft==0.15.2','sentencepiece==0.2.1','datasets==4.4.2',
    'huggingface-hub<1','numpy==2.2.6','qdrant-client==1.17.0','networkx>=3.4,<4',
    'langgraph==1.0.8','langgraph-checkpoint-sqlite==3.0.3','pydantic-settings==2.12.0',
    'beautifulsoup4','defusedxml','psutil','httpx>=0.28,<1')
run(py,'-c','import torch,FlagEmbedding,hp_rag.api; print(torch.cuda.get_device_name(0))')
def fetch(url,target):
    run('curl','-fLsS','--retry','4',url,'-o',target)
if not Path('qdrant').exists():
    fetch('https://github.com/qdrant/qdrant/releases/download/v1.17.0/qdrant-x86_64-unknown-linux-musl.tar.gz','qdrant.tar.gz')
    run('tar','-xzf','qdrant.tar.gz')
if not Path('bin/ollama').exists():
    if not shutil.which('zstd'):
        run('apt-get','update','-qq')
        run('apt-get','install','-y','-qq','zstd')
    fetch('https://ollama.com/download/ollama-linux-amd64.tar.zst','ollama.tar.zst')
    run('tar','--zstd','-xf','ollama.tar.zst')
run('./qdrant','--version')
print('Software ready')''')
cell('''services=globals().get('services',{})
def start(label,url,args):
    if label not in services or services[label].poll() is not None:
        with open(label+'.log','w') as log:
            services[label]=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
    for _ in range(600):
        if services[label].poll() is not None: break
        try:
            if requests.get(url,timeout=2).ok: return
        except requests.RequestException: pass
        time.sleep(1)
    raise RuntimeError(Path(label+'.log').read_text()[-1500:])
db='http://127.0.0.1:6333'
args=['./qdrant']
if not (work/'storage/collections'/name).exists(): args+=['--snapshot',snapshot+':'+name]
print('Restoring vector index',flush=True)
start('vector',db+'/readyz',args)
if not any(a['alias_name']=='hp_semantic' for a in requests.get(db+'/aliases').json()['result']['aliases']):
    requests.post(db+'/collections/aliases',json={'actions':[{'create_alias':{'collection_name':name,'alias_name':'hp_semantic'}}]}).raise_for_status()
run(py,'worker.py','check')
start('inference','http://127.0.0.1:11434/api/version',['./bin/ollama','serve'])
print('Downloading Qwen and both BGE models',flush=True)
run('./bin/ollama','pull','qwen3.5:9b-q4_K_M',stdout=subprocess.DEVNULL,stderr=open('pull.log','w'))
run(py,'-c','from worker import settings; from hp_rag.models import weights; c=settings(); print(weights(c)); print(weights(c,True))')
print('Ready for questions')''')
cell('''def ask(question,thread):
    result=subprocess.run([str(py),'worker.py','ask'],input=json.dumps([question,thread])+'\\n',
                          text=True,capture_output=True,timeout=1200,env=dict(os.environ,HF_HUB_OFFLINE='1'))
    Path('last-turn.log').write_text(result.stderr)
    if result.returncode: raise RuntimeError(result.stderr[-1600:])
    return json.loads(next(line[10:] for line in reversed(result.stdout.splitlines()) if line.startswith('HP_RESULT ')))
def show(reply):
    print(reply['answer'])
    print('Verified' if reply['verified'] else 'Unverified', '· Partial' if reply['partial'] else '')
    if reply['failure']: print(reply['failure_stage'],reply['failure'])
    for ref in reply['sources']:
        print('  ',ref.get('source_id',ref.get('id')),ref.get('chapter_title',''))
    print()
print('Testing retrieval, generation, citations and verification…',flush=True)
trial=ask("What is the name of Harry Potter's snowy owl?",str(uuid.uuid4()))
show(trial)
if not (trial['verified'] and trial['sources'] and 'hedwig' in trial['answer'].lower()):
    print('The smoke test did not pass. Review last-turn.log before trusting results.')
else: print('End-to-end smoke test passed.')''')
cell('''conversation=str(uuid.uuid4())
question=widgets.Textarea(placeholder='Ask a question about the seven books…',layout=widgets.Layout(width='100%',height='78px'))
send=widgets.Button(description='Ask',button_style='primary')
reset=widgets.Button(description='New conversation',layout=widgets.Layout(width='165px'))
history=widgets.Output()
def submit(_):
    text=question.value.strip()
    if not text or send.disabled: return
    send.disabled=reset.disabled=True
    send.description='Reading…'
    try:
        with history:
            print('You ·',text,flush=True)
            show(ask(text,conversation))
        question.value=''
    finally:
        send.description='Ask'
        send.disabled=reset.disabled=False
def clear(_):
    global conversation
    conversation=str(uuid.uuid4())
    history.clear_output()
    question.value=''
send.on_click(submit)
reset.on_click(clear)
display(widgets.VBox([history,question,widgets.HBox([send,reset])]))''')
(out/'HP-Reading-Room.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=0,
    metadata=dict(accelerator='GPU',colab=dict(gpuType='T4'),kernelspec=dict(name='python3',display_name='Python 3')),
    cells=cells),indent=1),encoding='utf-8')
