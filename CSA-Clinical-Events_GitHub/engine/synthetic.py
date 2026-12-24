import copy
from phase6.terms import restore_predictions

def check_synthetic(terms):
    forms={s+'痛':['疼痛','anatomy_list',s] for s in terms.sites}
    forms.update(terms.compounds)
    assert len(forms)==19
    records=[]
    for surface,(name,role,attr) in sorted(forms.items()):
        for state in ('','否定','不确定'):
            gold=dict(core_name=name,tendency=state,anatomy_list=[],character=[])
            gold[role]=[attr]
            source=[dict(text=surface,event=[gold])];before=copy.deepcopy(source)
            aligned,n=terms.align_rows(source)
            assert n==1 and aligned[0]['event'][0]['core_name']==surface and before==source
            for present in [True,False]:
                raw=copy.deepcopy(aligned)
                if not present:raw[0]['event'][0][role]=[]
                _,final,_=restore_predictions(raw,terms)
                assert final==source and restore_predictions(final,terms)[1]==source
                records.append(dict(surface=surface,state=state or '肯定',attribute_present=present,passed=True))
    return records
