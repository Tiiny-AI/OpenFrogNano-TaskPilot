"""Trusted patch-export command for Hermes; no host subprocesses on import."""

import re
import shlex


_EXPORT_PROGRAM = r'''import base64,gzip,hashlib,json,os,subprocess
from pathlib import Path
base=subprocess.check_output(['git','rev-parse','--verify',__BASE__+'^{commit}']).decode('ascii').strip()
journal=Path(__JOURNAL__)
excluded=__EXCLUSIONS__
if journal.exists():
    preparation=json.loads(journal.read_text())
    if preparation.get('status')!='complete' or preparation['after']['head']!=base:
        raise RuntimeError('Incomplete or mismatched environment preparation')
    for name,expected in preparation.get('generated_untracked',{}).items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or path.is_symlink() or not path.is_file():
            raise RuntimeError('Invalid preparation artifact')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected['sha256'] or path.stat().st_mode & 0o7777 != expected['mode']:
            raise RuntimeError('Preparation artifact changed: '+name)
        excluded.append(':(exclude,literal)'+name)
subprocess.run(['git','-c','core.hooksPath=/dev/null','add',__ADD_MODE__,'--','.']+excluded,check=True)
selection=[base,'--','.']+excluded
comparison=__COMPARISON__
def diff():
    return subprocess.check_output(['git','-c','core.quotePath=true','diff','--no-ext-diff','--no-textconv','--binary']+comparison+selection)
def non_utf8(raw):
    try:
        raw.decode('utf-8')
        return False
    except UnicodeDecodeError:
        return True
p=diff()
if non_utf8(p):
    # --binary only encodes files Git considers binary. Compressed inventories
    # without NUL bytes can otherwise become raw, non-UTF-8 text hunks.
    entries=subprocess.check_output(['git','diff','--raw','--no-renames','--no-ext-diff','--no-textconv','--abbrev=40','-z']+comparison+selection).split(b'\0')
    binary=[]
    for i in range(0,len(entries)-1,2):
        oldmode,newmode,oldoid,newoid,status=entries[i].split()
        name=entries[i+1]
        contents=[]
        if oldmode[1:] in (b'100644',b'100755',b'120000'):
            contents.append(subprocess.check_output(['git','cat-file','blob',oldoid.decode('ascii')]))
        if newmode in (b'100644',b'100755',b'120000'):
            if comparison:
                contents.append(subprocess.check_output(['git','cat-file','blob',newoid.decode('ascii')]))
            else:
                path=Path(os.fsdecode(name))
                contents.append(os.fsencode(os.readlink(str(path))) if path.is_symlink() else path.read_bytes())
        if any(non_utf8(content) for content in contents):
            binary.append(name)
    if not binary:
        raise RuntimeError('Non-UTF-8 patch has no identifiable binary file')
    def attribute(name):
        # C-quote an anchored literal Git attribute pattern, escaping glob
        # metacharacters separately. Paths may contain tabs/newlines or bytes.
        pattern=b'/' + b''.join((b'\\'+bytes([c])) if c in b'\\*?[' else bytes([c]) for c in name)
        quoted=b''.join(b'\\\\' if c==92 else b'\\"' if c==34 else bytes([c]) if 32<=c<127 else ('\\%03o'%c).encode('ascii') for c in pattern)
        return b'"'+quoted+b'" -diff\n'
    attributes=Path(os.fsdecode(subprocess.check_output(['git','rev-parse','--git-path','info/attributes']).rstrip(b'\n')))
    if attributes.is_symlink() or (attributes.exists() and not attributes.is_file()):
        raise RuntimeError('Git attributes must be a regular file')
    original=attributes.read_bytes() if attributes.exists() else None
    attributes.parent.mkdir(parents=True,exist_ok=True)
    try:
        attributes.write_bytes((original or b'')+b'\n'+b''.join(attribute(name) for name in binary))
        p=diff()
        p.decode('utf-8')
    finally:
        if original is None:
            attributes.unlink()
        else:
            attributes.write_bytes(original)
# Never emit a checksum/transport envelope for an undecodable patch.
p.decode('utf-8')
print('FN_PATCH_BYTES='+str(len(p)))
print('FN_PATCH_SHA256='+hashlib.sha256(p).hexdigest())
print('FN_PATCH_GZIP_BASE64='+base64.b64encode(gzip.compress(p)).decode())
'''


def export_template(*, preparation_journal='/tmp/taskpilot-environment-preparation.json',
                    exclude_issue=False, stage_all=False):
    """Self-contained sandbox program; legacy dataset builders fill {base!r}."""
    return (_EXPORT_PROGRAM.replace('{', '{{').replace('}', '}}')
            .replace('__BASE__', '{base!r}').replace('__JOURNAL__', repr(str(preparation_journal)).replace('{', '{{').replace('}', '}}'))
            .replace('__EXCLUSIONS__', repr([':(exclude,literal)issue.md'] if exclude_issue else []).replace('{', '{{').replace('}', '}}'))
            .replace('__ADD_MODE__', repr('-A' if stage_all else '-N'))
            .replace('__COMPARISON__', repr(['--cached'] if stage_all else [])))


def export_command(base_commit, *, preparation_journal='/tmp/taskpilot-environment-preparation.json',
                   interpreter='python', exclude_issue=False):
    if not isinstance(base_commit, str) or not re.fullmatch('[0-9a-f]{40}', base_commit):
        raise ValueError('Require pinned base_commit')
    program = export_template(preparation_journal=preparation_journal,
                              exclude_issue=exclude_issue).format(base=base_commit)
    return shlex.quote(interpreter) + ' -c ' + shlex.quote(program)
