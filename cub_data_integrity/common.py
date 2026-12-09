"""Isolated outputs, provenance and phase-specific read boundaries."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
DEFAULT = PACKAGE/'runs/audit_v1'
MAIN = ROOT/'c3t_finetune_seeds/runs/stagea0_ft123'
TOP3 = ROOT/'multi_competitor_c3t/runs/stagea0_ft0123'
ORIGIN = ROOT/'c3t/runs/seed0'
HIST = ROOT/'c3t_final_audit/runs/seed0/test_review'
PCE = ROOT/'pce_sscbm_final_test/runs/seed0_test_once'
IMAGES = ROOT/'data/CUB_200_2011/images'
METHODS = ('B','C','D','M')
LABELS = dict(B='B',C='C',D='C3T Top-1',M='C3T Top-3')
PAIRS = (('D','B'),('M','B'),('D','C'),('M','C'))
METRICS = ('Overall','Macro_F1','Balanced')
STAGEA_SHA = '84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c'


def require(value, message):
    if not value:
        raise RuntimeError('CUB_INTEGRITY_STOP: '+message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,value,immutable=False):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if immutable and p.exists():
        require(read(p)==value,'immutable audit artifact differs '+str(p))
        return
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def rows(path):
    path=Path(path)
    if path.suffix.lower()=='.xlsx':
        # Read a single-sheet review workbook without modifying it or relying on
        # an optional spreadsheet package. Formulas are read only via their
        # cached values; normal review fields are plain text cells.
        import posixpath
        import re
        import zipfile
        from datetime import datetime,timedelta
        import xml.etree.ElementTree as ET
        ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
            'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
            'p':'http://schemas.openxmlformats.org/package/2006/relationships'}
        with zipfile.ZipFile(path,'r') as book:
            workbook=ET.fromstring(book.read('xl/workbook.xml'))
            sheets=workbook.find('m:sheets',ns)
            require(sheets is not None and len(sheets)==1,'review workbook must contain exactly one worksheet')
            rel_id=sheets[0].get('{'+ns['r']+'}id')
            rels=ET.fromstring(book.read('xl/_rels/workbook.xml.rels'))
            targets={e.get('Id'):e.get('Target') for e in rels.findall('p:Relationship',ns)}
            target=targets.get(rel_id)
            require(bool(target) and not target.startswith(('http:','https:','file:')),
                    'invalid review workbook worksheet relationship')
            sheet_path=posixpath.normpath(target.lstrip('/') if target.startswith('/') else posixpath.join('xl',target))
            require(sheet_path.startswith('xl/'),'worksheet path escapes workbook')
            shared=[]
            try:shared_root=ET.fromstring(book.read('xl/sharedStrings.xml'))
            except KeyError:shared_root=None
            if shared_root is not None:
                shared=[''.join(t.text or '' for t in item.findall('.//m:t',ns)) for item in shared_root.findall('m:si',ns)]
            root=ET.fromstring(book.read(sheet_path))
            sheet_data=root.find('m:sheetData',ns)
            require(sheet_data is not None,'review worksheet has no sheetData')
            matrix=[]
            for row in sheet_data.findall('m:row',ns):
                values={}
                for cell in row.findall('m:c',ns):
                    ref=cell.get('r','');letters=re.match(r'[A-Z]+',ref)
                    require(letters is not None,'invalid worksheet cell reference '+ref)
                    col=0
                    for char in letters.group():col=col*26+ord(char)-64
                    kind=cell.get('t','');value=cell.find('m:v',ns)
                    if kind=='inlineStr':
                        text=''.join(t.text or '' for t in cell.findall('.//m:t',ns))
                    elif value is None:text=''
                    elif kind=='s':
                        index=int(value.text or '0');require(index<len(shared),'shared string index out of range');text=shared[index]
                    elif kind=='b':text='TRUE' if value.text=='1' else 'FALSE'
                    else:text=value.text or ''
                    values[col]=text
                if values:matrix.append(values)
        require(bool(matrix),'empty review worksheet')
        max_col=max(matrix[0]);headers=[matrix[0].get(i,'').strip() for i in range(1,max_col+1)]
        require(all(headers) and len(headers)==len(set(headers)),'blank or duplicate review workbook headers')
        required={'pair_id','decision','reviewer','review_date_UTC','notes'}
        require(required.issubset(headers),'review workbook columns must include '+', '.join(sorted(required)))
        result=[]
        for cells in matrix[1:]:
            if not any(v.strip() for v in cells.values()):continue
            item={h:cells.get(i+1,'').strip() for i,h in enumerate(headers)}
            date_value=item['review_date_UTC']
            if date_value:
                try:
                    serial=float(date_value)
                    item['review_date_UTC']=(datetime(1899,12,30)+timedelta(days=serial)).date().isoformat()
                except ValueError:pass
            result.append(item)
        return result
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))


def csv_write(path,data,fields=None):
    data=list(data)
    keys=fields or list(dict.fromkeys(k for row in data for k in row))
    require(keys,'empty CSV requires explicit columns')
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(data)


def setup(out):
    out=out.resolve()
    require(out.is_relative_to(PACKAGE/'runs'),'new audit outputs must stay under cub_data_integrity/runs')
    out.mkdir(parents=True,exist_ok=True)
    (out/'runtime').mkdir(exist_ok=True)
    os.environ['TMPDIR']=str(out/'runtime')
    import tempfile
    tempfile.tempdir=os.environ['TMPDIR']
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='',"launch with CUDA_VISIBLE_DEVICES='' (no GPU)")
    return out


def identities():
    result={k:v for k,v in read(MAIN/'evaluation/checkpoint_identities.json').items() if v['arm'] in ('B','C','D')}
    result.update({k:v for k,v in read(TOP3/'evaluation/checkpoint_identities.json').items() if v['arm']=='M'})
    require(set(result)=={f'seed{s}_{a}' for s in range(4) for a in METHODS},'all 16 endpoints')
    return result


def protect_polarity():
    """Only stat inventory and small seals; never regenerate the completed polarity analysis."""
    folder=ROOT/'cub_heldout_polarity'
    files=[p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files.append(ROOT/'CUB_HELDOUT_POLARITY_REPORT.md')
    small=[p for p in files if p.suffix=='.py' or p.name in {
        'CUB_HELDOUT_POLARITY_REPORT.md','PROTOCOL.json','COMPLETE.json','SUMMARY_COMPLETE.json','VALIDATION.json'}]
    return dict(stat_inventory={str(p.relative_to(ROOT)):[p.stat().st_size,p.stat().st_mtime_ns] for p in sorted(files)},
                small_seal_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(small)})


class Boundary:
    """All scripts deny datasets/TEST predictions; only scan may read registered image bytes.

    Historical text metrics/manifests are allowed evidence, never fed to a model.
    No torch/model loader, subprocess, network, optimizer or write to old artifacts.
    """
    def __init__(self,out,phase,allowed=(),image_paths=(),publish=False):
        self.out,self.phase=out.resolve(),phase
        self.allowed={Path(p).resolve() for p in allowed}
        self.images={Path(p).resolve() for p in image_paths}
        self.publish=publish;self.denials=[]
        self.path=self.out/'access_audits'/(phase+'_'+str(time.time_ns())+'.json')

    def audit(self,event,args):
        if event in {'subprocess.Popen','os.system','socket.connect','socket.getaddrinfo','urllib.Request'}:
            self.deny(event,str(args)[:200])
        if event=='import' and args and str(args[0]).split('.')[0] in {'torch','torchvision','pytorch_lightning','tensorflow'}:
            self.deny(event,'model libraries are outside this audit')
        if event in {'os.remove','os.rmdir','os.mkdir','os.rename'}:
            for x in (args[:2] if event=='os.rename' else args[:1]):
                if isinstance(x,(str,bytes,os.PathLike)) and not Path(os.fsdecode(x)).resolve().is_relative_to(self.out):
                    self.deny(event,str(x))
        if event!='open' or not args or isinstance(args[0],int):return
        p=Path(os.fsdecode(args[0])).resolve()
        mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (
            isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
        if writing:
            if p==Path(os.devnull) or p.is_relative_to(self.out) or (
                self.publish and p==ROOT/'CUB_DATA_INTEGRITY_AUDIT.md'):return
            self.deny(event,'write '+str(p))
        if p.is_relative_to(self.out):return
        if p.name.lower() in {'train.pkl','val.pkl','test.pkl'}:
            self.deny(event,'raw labels/dataset forbidden '+str(p))
        if 'test' in p.name.lower() and p.suffix.lower() in {'.npz','.npy','.pt','.pth','.pkl','.joblib'}:
            self.deny(event,'TEST prediction/cache/checkpoint forbidden '+str(p))
        if p.is_relative_to(IMAGES):
            if p not in self.images:self.deny(event,'unregistered image '+str(p))
            return
        if p in self.allowed:return
        if p.is_relative_to(ROOT):
            if p.is_relative_to(ROOT/'.venv') or p.suffix in {'.py','.pyc','.pyi','.so'}:return
            self.deny(event,'unregistered input '+str(p))

    def deny(self,event,reason):
        self.denials.append(dict(event=event,reason=reason))
        raise PermissionError('CUB_INTEGRITY_BOUNDARY: '+reason)

    def __enter__(self):
        require(not any(n in sys.modules for n in ('torch','torchvision','tensorflow')),'fresh no-model CLI required')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        sys.addaudithook(self.audit)
        return self

    def __exit__(self,kind,error,tb):
        write(self.path,dict(phase=self.phase,success=error is None,denials=self.denials,
            raw_TEST_dataset_read=False,TEST_performance_evaluation=False,
            registered_image_reads_allowed=len(self.images),GPU_used=False))
        if error is None:require(not self.denials,'denial recorded')
        return False
