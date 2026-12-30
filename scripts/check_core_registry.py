"""Deterministic core Python source inventory refresh.
Preserves existing human-written purpose/status fields and all noncore entries.
Names are AST top-level definitions, not assertions of supported public API.
"""
from pathlib import Path
import argparse,ast,hashlib,json,collections

def update(root):
 root=Path(root);old=json.loads((root/'code_registry.json').read_text(encoding="utf-8"));new={k:dict(v) for k,v in old.items()};added=[];changed=[];symbol_changes=[]
 files=sorted((root/'fibernet').rglob('*.py'))
 for p in files:
  k=p.relative_to(root).as_posix();data=p.read_bytes();tree=ast.parse(data,filename=k)
  symbols=[x.name for x in tree.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))]
  digest=hashlib.sha256(data).hexdigest()
  if k not in new:
   doc=ast.get_docstring(tree);purpose=next((x.strip() for x in (doc or '').splitlines() if x.strip()),None)
   if purpose is None:purpose='Python source module: '+k.removesuffix('.py').replace('/','.')
   status='archived' if any(x.startswith('_archived') for x in p.relative_to(root).parts) or p.stem.startswith('archived_') else 'active'
   new[k]={'purpose':purpose,'sha256':digest,'status':status,'symbols':symbols};added.append(k)
  else:
   v=new[k]
   if v.get('sha256')!=digest:changed.append(k)
   if v.get('symbols')!=symbols:symbol_changes.append(k)
   v['sha256']=digest;v['symbols']=symbols
   assert v.get('purpose')==old[k].get('purpose') and v.get('status')==old[k].get('status')
 for k in old:
  if not k.startswith('fibernet/') or not k.endswith('.py'):assert new[k]==old[k]
 assert len([k for k in new if k.startswith('fibernet/') and k.endswith('.py')])==len(files)
 return dict(sorted(new.items())),{'core_files':len(files),'new_records':added,'refreshed_hashes':changed,'refreshed_symbols':symbol_changes,'human_metadata_preserved':True,'noncore_unchanged':True}

def check(root, registry=None):
    new,receipt=update(root)
    old=json.loads(Path(registry or Path(root)/'code_registry.json').read_text(encoding="utf-8"))
    differences=[k for k in sorted(old.keys()|new.keys()) if old.get(k)!=new.get(k)]
    return differences

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--output')
    ap.add_argument('--receipt')
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--registry')
    a=ap.parse_args()
    if a.check:
        if a.output or a.receipt:ap.error('--check does not write output')
        differences=check(a.root,a.registry)
        print(json.dumps({'different_records':differences,'current':not differences}))
        raise SystemExit(bool(differences))
    if a.registry or not a.output or not a.receipt:ap.error('refresh requires --output and --receipt')
    new,r=update(a.root)
    Path(a.output).write_bytes((json.dumps(new,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    Path(a.receipt).write_bytes((json.dumps(r,indent=2)+'\n').encode('utf-8'))
    print({k:(len(v) if isinstance(v,list) else v) for k,v in r.items()})
