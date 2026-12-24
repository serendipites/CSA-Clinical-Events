"""Local-only, deterministic C-EMRs study. No clinical text in logs or reports."""
import collections, csv, hashlib, io, json, os, re, subprocess, sys, tempfile, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE
PRIVATE = HERE/'private'
REPORT = HERE/'reports'
BATCH = PRIVATE/'cohort.json'
LOCK = HERE/'protocol.json'
ARCHIVE_SHA = '410115e75b249cd3a3dfcb3cdd7ebe89f3689a8afa00eaed1bc3c4470ee065b4'
METHODS = ['v5','gplinker','casrel','mengzi']
NAMES = {'v5':'V5','gplinker':'GPLinker','casrel':'CasRel','mengzi':'Mengzi-T5'}
SEED = 'C-EMRs/HPI/2027/v1'
SYMPTOMS = '头晕 眩晕 心悸 心慌 胸闷 气促 气短 呼吸困难 喘息 咳嗽 咳痰 咯血 发热 乏力 恶心 呕吐 反酸 腹胀 腹泻 水肿 多饮 多尿 口干 口渴 尿频 尿急'.split()
PAIN = '头痛 胸痛 腹痛 腰痛 咽痛'.split()
# These cues conservatively remove complaints mentioning a negative or ambiguous assertion.
NEG = '无|未|否认|不伴|排除|不详|待查|可能|考虑|[?？]'

def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(x):return hashlib.sha256(x.encode('utf8')).hexdigest()
def fingerprint(x):return sha(''.join(unicodedata.normalize('NFKC',x).lower().split()))
def filehash(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return Path(path).read_text(encoding='utf-8-sig')
def get(path):return json.loads(read(path))
def rows(path):
    raw=read(path).strip()
    return json.loads(raw) if raw.startswith('[') else [json.loads(l) for l in raw.splitlines() if l.strip()]
def check(ok,why):
    if not ok:raise ValueError(why)
def member(name,archive):
    # Read known members directly into memory. No archive path can create a file.
    raw=subprocess.check_output(['tar','-xOf',str(archive),'Data/'+name])
    return raw.decode('gb18030' if name.endswith('.csv') else 'utf-8-sig')

def sample(archive,chip):
    release=get(HERE/'configs/cemrs_source.json')
    check(filehash(archive)==release['sha256']==ARCHIVE_SHA,'Unexpected C-EMRs release')
    def table(name,sep=','):return list(csv.reader(io.StringIO(member(name,archive)),delimiter=sep))
    full=table('full_data.csv');sent=table('sentence.csv');txt=table('select_data.txt','\t');labels=member('label.txt',archive).splitlines()
    columns=sent[0];a=sent[1:];full_set={tuple(row[j] for j in [0,1,12,3,9]) for row in full[1:]}
    check(columns==['入院初诊','主诉','现病史','生命体征','专科检查'] and len(a)==18590 and len(full)==18625 and all(len(r)==5 and tuple(r) in full_set for r in a),'Schema mismatch')
    check(labels==member('label.csv',archive).splitlines()==[r[0] for r in a] and len(txt)==len(sent),'Labels mismatch')
    source={};known=set()
    for k in ['train','dev','test']:
        path=chip/f'{k}.json';source[k]=filehash(path);known.update(fingerprint(r['text']) for r in rows(path))
    base=collections.Counter(labels); groups=collections.defaultdict(list);skips=collections.Counter()
    dates=re.compile(r'(?<!\d)(?:19|20)\d{2}(?:年|[.\-/])\d{1,2}(?:(?:月|[.\-/])\d{1,2}日?|月)?')
    sensitive=re.compile(r'姓名|电话|住址|身份证|病历号|住院号|病案号|家庭地址|联系人|床号|\d{6,}|[A-Za-z\d._%+-]+@[A-Za-z\d.-]+|(?:街|路)\d+号|患者[\u4e00-\u9fa5]{2,4}[，, ](?:男|女)')
    def clean(s):return dates.sub('〔日期〕',re.sub(r'[\x00-\x1f]+',' ',s).strip())
    for i,r in enumerate(a,1):
        dx,cc,hpi=r[:3];hpi=clean(hpi);cc=clean(cc)
        if len(hpi)<20 or hpi.lower() in ('null','nan'):skips['missing_short']+=1;continue
        if sensitive.search(hpi+' '+cc):skips['screen']+=1;continue
        key=fingerprint(hpi)
        if key in known or fingerprint(r[2]) in known or fingerprint(cc+hpi) in known:skips['chip_overlap']+=1;continue
        groups[key].append((i,dx,cc,hpi))
    pool=collections.defaultdict(list)
    for k,g in groups.items():
        if len({item[1] for item in g})>1:skips['multi_diagnosis_rows']+=len(g);continue
        skips['duplicate']+=len(g)-1
        i,dx,cc,hpi=g[0];hits=[]
        if not re.search(NEG,cc):hits=[s for s in SYMPTOMS+PAIN if s in cc and s in hpi]
        pool[dx].append(dict(row=i,dx=dx,text=hpi,anchors=hits,rank=sha(SEED+k)))
    selected=[]
    for dx in sorted(base):
        check(len(pool[dx])>=40,'Too few eligible records')
        selected.extend(sorted(pool[dx],key=lambda x:x['rank'])[:40])
    selected.sort(key=lambda x:sha('order'+x.pop('rank')))
    for i,x in enumerate(selected,1):x['id']=f'CE-{i:04d}'
    check(len(selected)==400 and len({fingerprint(r['text']) for r in selected})==400,'Duplicate cohort')
    check(sum(skips.values())+sum(map(len,pool.values()))==len(a),'Cohort flow mismatch')
    audit={'archive':release,'full_rows':len(full)-1,'full_fields':full[0],'canonical':'Data/sentence.csv','columns':columns,'records':len(a),'encoding':'GB18030','diagnoses':dict(base),'label_match':len(labels),'tsv_rows_differ':sum(x!=y for x,y in zip(sent,txt)),'empty_cc':sum(not r[1].strip() for r in a),'empty_hpi':sum(not r[2].strip() for r in a),'excluded':dict(skips),'eligible':{k:len(pool[k]) for k in base},'eligible_total':sum(map(len,pool.values())),'sample':dict(collections.Counter(x['dx'] for x in selected)),'size':len(selected),'text_length_range':[min(len(r['text']) for r in selected),max(len(r['text']) for r in selected)],'n_with_anchors':sum(bool(x['anchors']) for x in selected)}
    return selected, audit
