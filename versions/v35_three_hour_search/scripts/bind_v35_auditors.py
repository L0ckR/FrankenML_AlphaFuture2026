"""Bind only new V35 auditor files after the reviewed candidate ZIP is final.

Refuses changed historical dependencies. Never changes old audits or receipts.
"""
import argparse, ast, hashlib, json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[3]

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def replace_assignment(path,name,value):
    source=path.read_text();module=ast.parse(source)
    matches=[node for node in module.body if isinstance(node,ast.Assign)
             and any(isinstance(t,ast.Name) and t.id==name for t in node.targets)]
    if len(matches)!=1:raise ValueError('ambiguous_assignment:'+name)
    node=matches[0];lines=source.splitlines(keepends=True)
    lines[node.lineno-1:node.end_lineno]=[name+' = '+repr(value)+'\n'];path.write_text(''.join(lines))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('archive',type=Path);args=parser.parse_args()
    archive=args.archive.resolve();sha=digest(archive)
    if archive.parent != ROOT/'submissions' or 'v35_' not in archive.name:raise ValueError('not_new_v35_archive')
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or any(Path(n).name!=n or not n.endswith('.py') for n in names):raise ValueError('archive_not_flat_py')
        inventory={n:hashlib.sha256(z.read(n)).hexdigest() for n in names}
    full=ROOT/'scripts/audit_v35_tools.py';atomic=ROOT/'scripts/audit_v35_atomic_ensemble.py'
    reader=ROOT/'versions/v35_three_hour_search/scripts/audit_v35_tool_reader.py'
    resource=ROOT/'versions/v35_three_hour_search/scripts/resource_contract.py'
    # There is one prospectively reviewed new release, never an old archive alias.
    replace_assignment(full,'ARCHIVE_SHA256',{'v35':sha})
    replace_assignment(reader,'V32_ARCHIVE_SHA256',sha)
    replace_assignment(reader,'RESOURCE_CONTRACT_SHA256',digest(resource))
    replace_assignment(atomic,'V35_ARCHIVE_SHA256',sha)
    replace_assignment(atomic,'TOOL_READER_SHA256',digest(reader))
    module=ast.parse(atomic.read_text());old=next(ast.literal_eval(n.value) for n in module.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ATOMIC_SOURCE_SHA256' for t in n.targets))
    replace_assignment(atomic,'ATOMIC_SOURCE_SHA256',{name:inventory[name] for name in old})
    module=ast.parse(full.read_text());deps=next(ast.literal_eval(n.value) for n in module.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='DEPENDENCY_SHA256' for t in n.targets))
    owned={str(p) for p in [atomic,reader,resource]}
    for name,expected in deps.items():
        if name not in owned and digest(name)!=expected:raise ValueError('historical_dependency_changed:'+name)
    deps.update({str(p):digest(p) for p in [atomic,reader,resource]})
    replace_assignment(full,'DEPENDENCY_SHA256',deps)
    print(json.dumps({'archive':str(archive),'archive_sha256':sha,'qualifier_sha256':digest(full),'atomic_sha256':digest(atomic),'reader_sha256':digest(reader),'resource_sha256':digest(resource)},indent=2))

if __name__=='__main__':main()
