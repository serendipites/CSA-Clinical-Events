"""Publication figures. Text, rules, estimates and intervals are separate from the page layout."""
import csv,os,statistics as st,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent
ROOT=P.parent
R=ROOT/'aggregates'
TARGET=ROOT/'build'/'figures'
TARGET.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(ROOT/'.runtime/matplotlib')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
import numpy as np
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
rows=lambda p:list(csv.DictReader(p.read_text(encoding='utf-8-sig').splitlines()))
sens=rows(R/'sensitivity.csv'); ext=rows(R/'review_external_paired.csv'); per=rows(R/'figures/per_seed.csv')
archs=['gplinker','v5'];names=['GPLinker','MedEventGP']
def histories():
    path=R/'epoch_metrics.csv'
    logs={}
    for q in rows(path):
        h=logs.setdefault((q['architecture'],q['mode'],q['seed']),[])
        assert int(q['epoch'])==len(h)+1 and 1e-5<float(q['loss_sum'])<50
        h.append((float(q['dev_F1'])*100,float(q['loss_sum'])))
    assert len(logs)==len(per)==50
    for r in per:
        h=logs[r['architecture'],r['mode'],r['seed']];y=[q[0] for q in h]
        assert max(y)<72 and min(y)>15 and len(h)<=260
        assert np.argmax(y)+1==int(r['epoch']) and abs(max(y)-float(r['dev']))<1e-5
    print('Verified',len(logs),'runs,',sum(map(len,logs.values())),'epochs')
    return logs
logs=histories()
ink='#152f41';muted='#485e6e';teal='#006d73';rust='#b24c22';light='#d7e1e5';bg='#eef5f5';cols=[teal,rust]
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b2c2c9','text.color':ink,'xtick.color':muted,'ytick.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'axes.titlesize':10,'axes.titleweight':'bold','axes.unicode_minus':False})
def save(fig,stem):
    for file in ('pdf','png'):
        fig.savefig(TARGET/(stem+'_'+lang+'.'+file),dpi=400,facecolor='white',bbox_inches='tight',pad_inches=.07)
    plt.close(fig)
def diagram(height):
    f=plt.figure(figsize=(7.4,height));a=f.add_axes([0,0,1,1]);a.set(xlim=(0,100),ylim=(0,100));a.axis('off');return f,a
def tag(a,x,y,s,sz=9,b=False,c=ink,align='center'):
    return a.text(x,y,s,ha=align,va='center',fontsize=sz,fontweight='bold' if b else 'normal',color=c,linespacing=1.28)
def rect(a,x,y,w,h,fc,ec='none',lw=.9):
    a.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,linewidth=lw))
def arrow(a,x,y,xx,yy,c=muted):
    a.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',color=c,linewidth=1.05,mutation_scale=10,shrinkA=1,shrinkB=1))
def panel(a,x,y,w,title,content,tint=teal):
    rect(a,x,y,w,16,'white',light);rect(a,x,y+15.3,w,.7,tint)
    tag(a,x+w/2,y+10.5,title,9.6,True,tint);tag(a,x+w/2,y+4.4,content,8.5)
def framework():
    f,a=diagram(4.6)
    rect(a,.4,82,99.2,17,ink)
    tag(a,3,94,L('LOCKED TERMINOLOGY INVENTORY','冻结术语表'),9.3,True,'white','left')
    tag(a,3,87.5,L('23 surface forms    /    4 aliases    +    9 pain compounds    +    10 other expressions','23 个登记词形      /      4 组别名    +    9 种疼痛组合    +    10 种其他表达'),9,False,'white','left')
    tag(a,1,76,L('A   TRAINING','A   训练阶段'),10,True,teal,'left')
    tag(a,99,76,L('Reference tuples available','使用训练标注'),8.8,False,muted,'right')
    panel(a,1,56,27,L('Narrative + tuple','原文与规范事件'),L('Core, assertion, attributes','主体、状态、属性'))
    panel(a,35,56,30,L('Recover span targets','恢复训练跨度'),L('Match aliases or rewrite core','查找别名或改写主体'))
    panel(a,72,56,27,L('Fit either extractor','分别训练抽取器'),'GPLinker / MedEventGP')
    arrow(a,28.3,64,34.7,64);arrow(a,65.3,64,71.7,64);arrow(a,50,81.7,50,72.5,teal)
    a.plot([1,99],[50,50],color=light,lw=.9,linestyle='--')
    tag(a,1,44,L('B   INFERENCE','B   推理阶段'),10,True,rust,'left')
    tag(a,99,44,L('Unlabeled narrative only','仅输入无标注原文'),8.8,False,muted,'right')
    panel(a,1,24,27,L('Predict spans','预测表面跨度'),L('Extract and link attributes','抽取属性并建立关联'),rust)
    panel(a,35,24,30,L('Restore the core','还原规范主体'),L('Use the locked mapping','查找冻结映射'),rust)
    panel(a,72,24,27,L('Complete attributes','补全隐含属性'),L('Append only if missing','仅追加缺失值'),rust)
    arrow(a,28.3,32,34.7,32);arrow(a,65.3,32,71.7,32)
    a.plot([85.5,85.5,22],[56,52.4,52.4],color=muted,lw=1.05);arrow(a,22,52.6,22,40.4)
    tag(a,52,54.5,L('Selected checkpoint','选定检查点'),8,False,muted)
    arrow(a,85.5,23.7,85.5,17,rust);rect(a,1,1,98,15.3,bg)
    tag(a,3,11.7,L('STRUCTURED EVENT','结构化事件'),9.5,True,teal,'left')
    tag(a,3,5.3,L('Canonical core     +     predicted assertion     +     site list     +     feature list','规范主体      +      模型预测的状态      +      解剖部位列表      +      描述特征列表'),9.3,False,ink,'left')
    save(f,'fig1_pipeline')
def example():
    f,a=diagram(3.36)
    tag(a,1,95,L('Constructed example','构造示例'),10,True,ink,'left')
    tag(a,99,95,L('Character offsets start at 0','字符索引从 0 开始'),8.5,False,muted,'right')
    for j,ch in enumerate('无持续性腹痛'):
        x=1+j*9;rect(a,x,72,8.6,13,['#fce8df','#ebf1f6','#ebf1f6','#ebf1f6','#d3eeea','#d3eeea'][j]);tag(a,x+4.3,78.5,ch,14,True,[rust,ink,ink,ink,teal,teal][j]);tag(a,x+4.3,88.3,str(j),8.2)
    tag(a,1.1,66,L('negation','否定'),7.5,False,rust,'left');tag(a,23.8,66,L('persistent','持续性'),8.5,False,muted);tag(a,45.7,66,L('abdominal pain','腹痛'),8.0,True,teal)
    tag(a,60,81,L('The core 疼痛 is absent.','原文没有连续的“疼痛”。'),9.5,True,ink,'left');tag(a,60,73,L('腹痛 spans positions 4–5.','“腹痛”位于第 4 至 5 位。'),8.8,False,muted,'left');tag(a,60,65,L('腹 also spans position 4.','“腹”也占据第 4 位。'),8.8,False,muted,'left')
    X=[2,39,56,72,87];headers=[L('Representation','表示阶段'),L('Core','主体'),L('Site','部位'),L('Feature','描述'),L('Assertion','状态')]
    for j,(stage,core,site) in enumerate([(L('Training label','训练标签'),'疼痛','腹'),(L('Aligned target','对齐目标'),'腹痛','腹'),(L('Example prediction','示意预测'),'腹痛',L('empty','空')),(L('Restored output','还原结果'),'疼痛','腹')]):
        y=40-j*11
        if j in (1,3):rect(a,1,y-5,98,10.7,bg)
        for i,v in enumerate([stage,core,site,'持续性',L('negated','否定')]):tag(a,X[i],y,v,8.9,j in (1,3) and i in (1,2),teal if j in (1,3) and i in (1,2) else ink,'left' if i==0 else 'center')
    rect(a,1,46,98,11,ink)
    for i,s in enumerate(headers):tag(a,X[i],51.6,s,9,True,'white','left' if i==0 else 'center')
    save(f,'fig2_example')
def chart(ax):
    ax.set_axisbelow(True);ax.grid(axis='x',color=light,linewidth=.7);ax.tick_params(axis='y',length=0,labelsize=8.6)
def legend(f):
    f.legend(handles=[Line2D([],[],marker=m,lw=0,color=c,label=n,markersize=6) for m,c,n in zip(['o','s'],cols,names)],ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.56,.99),fontsize=9)
def dots():
    f,axs=plt.subplots(1,2,figsize=(7.45,3.4));f.subplots_adjust(left=.185,right=.98,bottom=.17,top=.77,wspace=.18);legend(f)
    for j,k in enumerate(['strict_micro','association_edge_micro']):
        a=axs[j];chart(a);a.set_title([L('A   Strict event F1','A   严格事件 F1'),L('B   Typed edge F1','B   关联边 F1')][j],loc='left');a.set_xlabel(L('Micro-F1 (%)','微平均 F1（%）'))
        labels=[L('No mapping','无映射'),L('Dictionary','仅词典'),L('Composition','仅组合'),L('Original','原规则'),L('Full pipeline','完整流程')];a.set_yticks(range(5),labels[::-1] if j==0 else ['']*5);a.set_ylim(-.54,4.54)
        for y,m in enumerate(['expanded','v5','composition','dictionary','raw']):
            if y==0:a.axhspan(-.48,.48,color=bg,zorder=-3)
            for idx,arch in enumerate(archs):
                vals=[float(r[k]) for r in per if r['architecture']==arch and r['mode']==m];assert len(vals)==5
                z=y+.15-.30*idx;maxi=max(vals);mini=min(vals);a.plot([mini,maxi],[z,z],color=cols[idx],alpha=.55,lw=1.0)
                a.scatter(vals,[z]*5,facecolors='white',edgecolors=cols[idx],s=14,linewidths=.8,marker=['o','s'][idx],zorder=3)
                a.scatter([st.mean(vals)],[z],c=cols[idx],s=30,marker=['o','s'][idx],zorder=4)
    save(f,'fig3_seeds')
def sensitivity():
    keys=['all_nine','common_three','other_six','腹痛','胸痛','头痛','腰痛'];labs=[L('All nine','全部九条'),L('Three common','常见三条'),L('Remaining six','其余六条'),L('Abdomen','腹痛'),L('Chest','胸痛'),L('Head','头痛'),L('Lower back','腰痛')]
    f,axs=plt.subplots(1,2,figsize=(7.45,3.84));f.subplots_adjust(left=.19,right=.98,bottom=.14,top=.81,wspace=.16);legend(f)
    for j,key in enumerate(['strict_micro_F1','association_edge_micro_F1']):
        a=axs[j];chart(a);a.set_title([L('A   Strict event F1','A   严格事件 F1'),L('B   Typed edge F1','B   关联边 F1')][j],loc='left');a.set_xlabel(L('Decrease (percentage points)','下降幅度（百分点）'));a.set_yticks(range(7),labs[::-1] if j==0 else ['']*7);a.axhspan(3.5,6.5,color=bg,zorder=-3);a.axvline(0,c=muted,lw=.8);a.set_xlim(-.19,5.4 if j==0 else 7.65);a.set_ylim(-.5,6.55)
        for i,k in enumerate(keys):
            for idx,arch in enumerate(archs):
                row=next(x for x in sens if x['architecture']==arch and x['metric']==key and x['disabled']==k);v,lo,hi=[float(row[q]) for q in ('drop_pp','low_pp','high_pp')];a.errorbar(v,6-i+.14-idx*.28,xerr=[[v-lo],[hi-v]],fmt=['o','s'][idx],ms=4.5,capsize=2.3,color=cols[idx],lw=1.2)
    save(f,'fig4_sensitivity')
def curves():
    f,axs=plt.subplots(1,2,figsize=(7.45,3.02));f.subplots_adjust(left=.09,right=.98,bottom=.18,top=.85,wspace=.18)
    for i,arch in enumerate(archs):
        a=axs[i];a.set_title(names[i],loc='left');a.grid(axis='y',color=light,lw=.65);a.set_axisbelow(True)
        for j,m in enumerate(['raw','expanded']):
            hh=[[v[0] for v in logs[arch,m,str(seed)]] for seed in range(42,47)]
            for h in hh:
                a.plot(np.arange(1,len(h)+1),h,color=cols[j],alpha=.23,lw=.6);a.scatter(np.argmax(h)+1,max(h),c=cols[j],s=12,marker=['o','s'][j],edgecolors='white',linewidths=.4,zorder=4)
            y=np.mean([h[:min(map(len,hh))] for h in hh],0);a.plot(np.arange(1,len(y)+1),y,color=cols[j],lw=1.5,ls=['--','-'][j],label=[L('No mapping','无映射'),L('Full pipeline','完整流程')][j])
        a.set(xlim=(0,260),ylim=(15,72),xlabel=L('Epoch','训练轮次'));a.legend(frameon=False,loc='lower right',fontsize=8.4)
    axs[0].set_ylabel(L('Development F1 (%)','开发集事件 F1（%）'));save(f,'fig5_training')
def transfer():
    f,axs=plt.subplots(1,2,figsize=(7.45,3.2),gridspec_kw={'width_ratios':[.94,1.1]});f.subplots_adjust(left=.155,right=.975,bottom=.18,top=.74,wspace=.35);legend(f)
    for j,a in enumerate(axs):
        chart(a);a.set_title([L('A   All findings','A   全部事件'),L('B   By core label','B   按主体分组')][j],loc='left');a.set_xlabel(L('Event F1 change (pp)','事件 F1 变化（百分点）'))
        a.axvline(0,color=muted,lw=.9);a.set_yticks([0,1],([L('External','外部'),L('Internal','内部')] if not j else [L('Other','其他'),L('Pain','疼痛')]));a.set_ylim(-.5,1.5);a.set_xlim((-.32,5.1) if not j else (-3.1,30.4))
        for y in [0,1]:
            for idx,arch in enumerate(archs):
                if not j and y:
                    r=next(r for r in rows(R/'figures/paired.csv') if r['model']==arch+'/expanded' and r['reference']==arch+'/dictionary' and r['metric']=='strict_micro_F1')
                else:
                    k=('pain_event' if y else 'other_event') if j else 'event';r=next(r for r in ext if r['comparison']==arch+'-expanded minus '+arch+'-dictionary' and r['metric']==k)
                v,lo,hi=[float(r[q]) for q in ('delta_pp','low','high')];z=y+.18-idx*.36
                a.errorbar(v,z,xerr=[[v-lo],[hi-v]],color=cols[idx],fmt=['o','s'][idx],ms=5,lw=1.5,capsize=3)
                a.text(v,z+(.10 if not idx else -.10),f'{v:+.2f}',color=cols[idx],fontsize=8.2,ha='center',va='bottom' if not idx else 'top')
    save(f,'fig6_transfer')
def loss():
    f,axs=plt.subplots(5,2,figsize=(7.45,8.45),sharex=True,layout='constrained')
    for i,(mode,en,cn) in enumerate([('raw','No mapping','无映射'),('dictionary','Dictionary','仅词典'),('composition','Composition','仅组合'),('v5','Original','原规则'),('expanded','Full pipeline','完整流程')]):
        for j,arch in enumerate(archs):
            a=axs[i,j]
            for k in range(5):
                ys=[v[1] for v in logs[arch,mode,str(k+42)]];a.plot(np.arange(1,len(ys)+1),ys,color=['#006d73','#a8431f','#5a47a6','#8b7219','#426995'][k],lw=.75,alpha=.9,label=str(k+42))
            a.set_yscale('log');a.set_ylim(1e-5,50);a.set_yticks([1e-4,1e-2,1]);a.set_title(names[j]+'   /   '+L(en,cn),loc='left',fontsize=9.5);a.grid(alpha=.22);a.set_xlim(0,260)
            if not i and not j:a.legend(fontsize=7,frameon=False,ncol=3,loc='upper right')
            if i==4:a.set_xlabel(L('Epoch','训练轮次'))
    f.supylabel(L('Sum of logged training losses (log scale)','训练各项损失之和（对数轴）'),fontsize=10)
    save(f,'figS1_losses')
from matplotlib import font_manager
installed={x.name for x in font_manager.fontManager.ttflist}
cjk=next((x for x in ['Microsoft YaHei','Noto Sans CJK SC','Noto Sans CJK JP','Source Han Sans SC','PingFang SC','SimHei','WenQuanYi Zen Hei'] if x in installed),None)
if not cjk: raise RuntimeError('Install Noto Sans CJK, then refresh the Matplotlib font cache.')
for lang in ['EN','CN']:
    L=lambda en,cn:cn if lang=='CN' else en
    mpl.rcParams['font.family']=[cjk,'DejaVu Sans'] if lang=='CN' else ['DejaVu Sans',cjk]
    for fun in (framework,example,dots,sensitivity,curves,transfer,loss):fun()
    print(lang,'7 figures, PNG and PDF')
