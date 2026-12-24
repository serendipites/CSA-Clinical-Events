import statistics as st

def rebuild(rows,diag,ext,contrast):
    def fmt(x):return f'{float(x):.2f}'
    def signed(x):return f'{float(x):+.2f}'.replace('-','−')
    def interval(r):return signed(r['delta_pp'])+' ['+signed(r['low'])+', '+signed(r['high'])+']'
    def val(x,k):return fmt(x[k])+' ± '+fmt(x[k+'_sd'])
    def table(en,zh,headers,widths,data):return [en,zh,headers,widths,data]
    tables={}
    label={'raw':'None','dictionary':'Dictionary','composition':'Composition','v5':'Original','expanded':'Full'}
    model={'gplinker':'GPLinker','v5':'MedEventGP'}
    al={r['mode']:r for r in rows('alignment.csv')}
    tables['audit']=table('Training supervision by alignment policy across 6,999 event annotations.','6,999 个训练事件在五种对齐策略下的监督覆盖情况。',
     'Policy|Missing|Collisions|Windowed|All fields|Usable links',[24,13,14,16,14,19],
     [[label[m]]+[f'{int(al[m][k]):,}' for k in ('core_not_found','core_collision','cores_in_windows','all_fields_in_one_window','usable_links')] for m in label])
    q=[]
    for a in model:
        for m in label:
            x=next(r for r in rows('figures/summary.csv') if (r['architecture'],r['mode'])==(a,m))
            q.append([model[a],label[m],fmt(x['dev']),val(x,'strict_micro'),val(x,'association_edge_micro'),fmt(x['anatomy_list_edge_micro']),fmt(x['character_edge_micro'])])
    tables['internal']=table('Internal results across five seeds per condition. All values are percentages.','内部评估结果。每种配置运行五个种子，数值均为百分制。',
     'Extractor|Policy|Dev|Event ± SD|Edge ± SD|Site|Feature',[19,18,9,18,18,8,10],q)
    q=[]
    for l,h in [('dictionary','raw'),('composition','raw'),('expanded','dictionary'),('expanded','composition'),('expanded','v5'),('expanded','raw')]:
        data=[]
        for arch in model:
            data.append(interval(contrast(arch,l,h)))
        q.append([label[l]+' − '+label[h],*data])
    tables['paired']=table('Within-architecture differences in internal strict event F1, in percentage points with paired 95% intervals.','同一架构内严格事件 F1 的差值与配对 95% 区间，单位为百分点。',
     'Contrast|GPLinker|MedEventGP',[34,33,33],q)
    q=[]
    for arch in model:
        for mode in ['dictionary','composition','expanded']:
            z=[r for r in diag if r['arch']==arch and r['mode']==mode]
            q.append([model[arch],label[mode]]+[f'{st.mean(r[k] for r in z):.1f}' if 'exact' in k else fmt(st.mean(r[k] for r in z)) for k in ['absent_exact','absent_R','literal_exact','literal_R']])
    tables['literal']=table('Strict event recall by literal availability of the canonical core. Mean counts and recall (%) across five seeds.','按规范主体能否在原文中逐字找到分层。报告五个种子的平均严格命中数及召回率（%）。',
     'Extractor|Policy|Absent TP|Recall / 109|Literal TP|Recall / 790',[20,18,15,16,15,16],q)
    q=[]
    for a in model:
        for m in label:
            for x in ext:
                if x['name']==a+'-'+m:q.append([model[a],label[m],val(x,'event'),fmt(x['edge']),fmt(x['pain_event']),fmt(x['other_event']),fmt(x['other_edge'])])
    tables['external']=table('Exploratory transfer to 400 C-EMRs histories. Seven conditions had five retained checkpoints each.','400 篇 C-EMRs 现病史的探索性迁移评估。七种配置各有五份保留权重。',
     'Extractor|Policy|Event ± SD|Edge|Pain|Other|Other edge',[19,18,19,10,10,10,14],q)
    ex=rows('review_external_paired.csv')
    def external(a,ref,k):return next(x for x in ex if x['comparison']==a+'-expanded minus '+a+'-'+ref and x['metric']==k)
    tables['decomp']=table('External differences after adding composition to the dictionary. Percentage points with paired 95% intervals.','在词典上加入组合对齐后的外部差值及配对 95% 区间，单位为百分点。',
     'Outcome|GPLinker|MedEventGP',[33,33.5,33.5],[[l]+[interval(external(a,'dictionary',k)) for a in model] for k,l in [('event','All events'),('edge','All edges'),('pain_event','Pain events'),('other_event','Other events'),('other_edge','Other edges')]])
    q=[]
    for r in rows('rule_review.csv'):
        q.append([r['surface'],r['core'],r['value'] or 'N/A',r['supporting_docs']+'/'+r['documents'],{'experimental':'Retained','existing_core':'Core conflict','low_support':'Low support','low_document_agreement':'Low support','ambiguous_target':'Ambiguous'}[r['status']]])
    tables['rules']=table('All 19 candidate mappings in the extension screen. Numerators count distinct supporting texts.','扩展阶段筛选的全部 19 个候选映射。分子为支持映射的去重文本数。',
     'Surface|Core|Value|Support|Decision',[28,19,12,14,27],q)
    assert [len(t[-1]) for t in tables.values()]==[5,10,6,6,7,5,19]
    for key,(_,_,header,widths,data) in tables.items():
        assert all(len(row)==len(widths)==len(header.split('|')) and all(v.strip() and v.lower() not in ('nonevar','nan','null') for v in row) for row in data)
    return tables
