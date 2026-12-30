from pathlib import Path
import json
from html import escape
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from model import BASE_AGE,BASE_TEN,FARMER,retire_masks,count,deciles,low_share,age_masks,age_at_qualification

DIR=Path(__file__).resolve().parent/"data"
st.set_page_config(page_title="شبیه‌ساز اصلاح بیمه کشاورزان",layout="wide",initial_sidebar_state="expanded")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;600;700;800&display=swap');
html,body,[data-testid="stAppViewContainer"],[data-testid="stSidebar"],[data-testid="stMarkdownContainer"],[data-testid="stWidgetLabel"],input,select,button {font-family:Vazirmatn,Tahoma,sans-serif;direction:rtl;text-align:right}
[data-testid="stIconMaterial"],.material-symbols-rounded {font-family:"Material Symbols Rounded"!important;direction:ltr}
[data-testid="stHorizontalBlock"] {direction:rtl}
.kpi-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,205px),1fr));gap:12px;direction:rtl;margin:6px 0 16px}
.kpi {background:white;border:1px solid #E1E9EB;border-radius:12px;padding:15px 16px;min-width:0;display:flex;flex-direction:column;justify-content:space-between;gap:12px;min-height:106px;box-sizing:border-box}
.kpi-label {font-size:0.91rem;font-weight:500;line-height:1.55;white-space:normal;overflow-wrap:anywhere;color:#334B55;text-align:right}
.kpi-value {font-family:Vazirmatn,Tahoma,Arial,sans-serif;color:#167C76;font-weight:700;font-size:clamp(1.25rem,1.9vw,1.8rem);line-height:1.28;white-space:normal;overflow-wrap:anywhere;direction:ltr;unicode-bidi:isolate;text-align:right;font-variant-numeric:tabular-nums}
[data-testid="stMarkdownContainer"] p {line-height:1.6}
[data-testid="stCaptionContainer"] {direction:rtl;text-align:right}
h1 {font-size:clamp(1.8rem,3vw,2.7rem)!important}
h2,h3 {font-size:clamp(1.25rem,2vw,1.8rem)!important}
[data-testid="stSidebar"] {background:#EAF1F2}
.block-container {padding-top:2.4rem;max-width:1450px}
h1,h2,h3 {font-family:Vazirmatn,Tahoma,sans-serif!important}
[data-testid="stAlert"] {direction:rtl}
</style>""",unsafe_allow_html=True)
TEAL="#167C76"; BLUE="#315B7D"; ORANGE="#D97736"; GRAY="#A5B6BF"
FA=str.maketrans("0123456789,.","۰۱۲۳۴۵۶۷۸۹٬٫")
def fa(x): return str(x).translate(FA)
def fmt(x): return fa(f"{x:,.0f}")
def pct(x): return "—" if x is None else fa(f"{x:.1f}")+"٪"
def rli(x): return "\u2067"+str(x)+"\u2069"
def label_dec(d): return "نامشخص" if d==0 else fa(d)
JOB={"strict":"کشاورزی و باغداری","livestock":"دامداری و پرورش دام","nomad":"عشایر","fish":"صیادی و آبزی‌پروری","worker":"کارگر کشاورزی","other":"سایر مشاغل","unknown":"نامشخص"}
STATUS={"active":"فعال","inactive":"غیرفعال"}
LINK={"no_record":"فاقد عضویت ثبت‌شده","dependent":"تحت پوشش تبعی صندوق","uncertain":"وضعیت عضویت نامشخص"}
SEX={"female":"زن","male":"مرد","unknown":"نامشخص"}
@st.cache_data(show_spinner="در حال خواندن داده‌های تجمیعی...")
def load(signature):
    r=pd.read_parquet(DIR/"retirement.parquet")
    e=pd.read_parquet(DIR/"entry.parquet")
    l=pd.read_csv(DIR/"lfs_age.csv")
    cols={"age","n","year"}
    if not cols.issubset(l.columns) or l.empty:
        raise ValueError("اطلاعات طرح آمارگیری نیروی کار کامل نیست.")
    for col in cols:
        l[col]=pd.to_numeric(l[col],errors="raise")
    if (not np.isfinite(l[list(cols)].to_numpy()).all() or
        not l.age.between(18,110).all() or (l.age%1!=0).any() or
        (l.n<0).any() or l.n.sum()<=0 or l.year.nunique()!=1 or l.age.duplicated().any()):
        raise ValueError("اطلاعات طرح آمارگیری نیروی کار اعتبارسنجی نشد.")
    return r,e,l.sort_values("age")

st.sidebar.markdown("## بیمه اجتماعی کشاورزان")
st.sidebar.caption("ابزار بررسی گزینه‌های اصلاحی")
page=st.sidebar.radio("صفحه تحلیل",["شرایط بازنشستگی","سقف سنی ورود"])
required=["retirement.parquet","entry.parquet","metadata.json","lfs_age.csv"]
if not all((DIR/f).exists() for f in required):
    st.title("شبیه‌ساز اصلاح قواعد صندوق")
    st.error("داده‌های لازم برای اجرای کامل داشبورد در دسترس نیستند. لطفاً نصب بسته کامل و آماده‌سازی داده‌های واقعی را بررسی کنید.")
    st.stop()
m=json.loads((DIR/"metadata.json").read_text(encoding="utf-8"))
if m.get("age_reference")!="1405/03":
    st.error("تاریخ مرجع داده نامعتبر است؛ داده را دوباره آماده کنید.")
    st.stop()
signature=tuple((DIR/f).stat().st_mtime_ns for f in required)
try:
    r,e,l=load(signature)
except (ValueError,OSError) as exc:
    st.error("داده‌های موردنیاز داشبورد قابل خواندن یا اعتبارسنجی نیستند.")
    st.stop()
st.sidebar.caption("مرجع سن داده‌های رفاه: خرداد ۱۴۰۵")
def metric_row(items):
    cards="".join(f'<div class="kpi"><div class="kpi-label">{escape(str(label))}</div><div class="kpi-value" dir="ltr">{escape(str(val))}</div></div>' for label,val in items)
    st.markdown('<div class="kpi-grid">'+cards+'</div>',unsafe_allow_html=True)

def chart(fig,height=360,zero_y=False):
    fig.update_layout(height=height,margin=dict(l=96,r=30,t=32,b=76),paper_bgcolor="white",plot_bgcolor="white",
        font=dict(family="Vazirmatn, Tahoma, Arial",size=13,color="#182F3B"),legend=dict(orientation="h",y=-.22,x=1,xanchor="right"),hoverlabel=dict(bgcolor="white"),bargap=.25)
    fig.update_xaxes(showgrid=False,showline=True,linecolor="#D5DFE3",zeroline=False,automargin=True,title_standoff=14)
    fig.update_yaxes(showgrid=False,showline=True,linecolor="#D5DFE3",zeroline=False,automargin=True,title_standoff=26,separatethousands=True)
    if zero_y: fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"responsive":True})

def bars(series,title="تعداد افراد",colors=None):
    if not any(len(v) and v.sum()>0 for _,v in series):
        st.info("در شرایط انتخاب‌شده فردی در این گروه وجود ندارد.")
        return
    f=go.Figure()
    for i,(name,values) in enumerate(series):
        f.add_bar(name=rli(name),x=[rli(x) for x in values.index],y=values.values,marker_color=(colors or [TEAL,GRAY,ORANGE])[i],hovertemplate="%{x}<br>%{y:,.0f}<extra></extra>")
    f.update_layout(barmode="group",yaxis_title=rli(title),showlegend=len(series)>1)
    chart(f,zero_y=True)

def distribution(base,affected,title,base_label,affected_label,base_description,other=None):
    st.subheader(title)
    st.caption(base_description)
    style=st.radio("نوع نمایش",["سهم هر دهک (درصد)","تعداد افراد"],horizontal=True,key=title)
    share=style=="سهم هر دهک (درصد)"
    def series(d):
        x=deciles(d)
        if share:
            x=x.drop(0)
            x=x/x.sum()*100 if x.sum() else x.astype(float)*np.nan
        return x.rename(index=label_dec)
    groups=[(affected_label,affected,TEAL),(base_label,base,GRAY)]
    if other is not None and count(other)>0: groups.append(("از دست‌دهندگان شرایط",other,ORANGE))
    f=go.Figure()
    if not count(affected):
        st.info("در سناریوی انتخاب‌شده فردی در گروه مورد تحلیل وجود ندارد.")
    elif share and not count(affected,affected.decile.between(1,10)):
        st.info("در گروه مورد تحلیل، دهک رفاهی معتبر ثبت نشده است؛ برای تعداد، نوع نمایش را تغییر دهید.")
    for name,d,color in groups:
        v=series(d)
        if count(d)==0 or (share and v.isna().all()): continue
        f.add_bar(name=rli(name),x=[rli(a) for a in v.index],y=v.values,marker_color=color,
            hovertemplate="%{x}<br>"+("%{y:.1f}٪" if share else "%{y:,.0f}")+"<extra>%{fullData.name}</extra>")
    f.update_layout(barmode="group",yaxis_title=rli("درصد" if share else "نفر"),xaxis_title=rli("دهک رفاهی"))
    if share: f.update_yaxes(ticksuffix="٪")
    if len(f.data): chart(f,zero_y=True)
    st.caption("در حالت درصدی، سهم هر دهک از مجموع افراد دارای دهک معتبر در همان گروه محاسبه می‌شود؛ سهم‌های هر گروه مجموعاً ۱۰۰ درصد است. دهک نامشخص فقط در حالت تعداد نمایش داده می‌شود.")
    tab=pd.DataFrame({"دهک":[label_dec(d) for d in deciles(affected).index]})
    for name,d,_ in groups:
        v=deciles(d)
        tab[name+" (تعداد)"]=v.values
        total=v.drop(0).sum()
        tab[name+" (درصد)"]=[round(100*v.loc[k]/total,2) if k!=0 and total else None for k in v.index]
    st.download_button("دریافت جدول دهکی (CSV)",tab.to_csv(index=False).encode("utf-8-sig"),file_name="decile_summary.csv",mime="text/csv",key=title+"csv")

if page=="شرایط بازنشستگی":
    st.title("تغییر شرایط بازنشستگی")
    st.caption("شبیه‌سازی احراز شروط سن و سابقه در میان بیمه‌پردازان اصلی فعال و غیرفعال صندوق")
    st.sidebar.divider(); st.sidebar.subheader("جامعه هدف")
    scope=st.sidebar.selectbox("گروه شغلی",["کشاورزان و گروه‌های وابسته","فقط کشاورزی و باغداری","کشاورزان همراه کارگران کشاورزی","سایر مشاغل","همه اعضای دارای شغل معتبر","همه اعضا"])
    jobs={"کشاورزان و گروه‌های وابسته":FARMER,"فقط کشاورزی و باغداری":["strict"],"کشاورزان همراه کارگران کشاورزی":FARMER+["worker"],"سایر مشاغل":["worker","other"],"همه اعضای دارای شغل معتبر":list(JOB)[:-1],"همه اعضا":list(JOB)}[scope]
    stat=st.sidebar.multiselect("وضعیت بیمه‌ای",list(STATUS),default=list(STATUS),format_func=STATUS.get)
    sexes=st.sidebar.multiselect("جنسیت",list(SEX),default=list(SEX),format_func=SEX.get)
    r=r[r.job_group.isin(jobs)&r.status.isin(stat)&r.sex.isin(sexes)]
    st.sidebar.divider(); st.sidebar.subheader("تنظیم سیاست")
    mode=st.sidebar.radio("نوع اصلاح",["add","replace"],format_func=lambda x:{"add":"افزودن مسیر جدید به قاعده فعلی","replace":"جایگزینی قاعده فعلی"}[x],key="ret_mode")
    age=st.sidebar.slider("حداقل سن بازنشستگی پیشنهادی",18,90,65,key="ret_age")
    years=st.sidebar.slider("حداقل سابقه (سال)",0,30,15,key="ret_year")
    extra=st.sidebar.slider("ماه اضافی سابقه",0,11,0,key="ret_month")
    months=years*12+extra
    target=st.sidebar.slider("حداکثر دهک مشمول اصلاح",1,10,10,key="ret_target")
    unk=st.sidebar.checkbox("اعمال اصلاح برای دهک نامشخص",value=True,disabled=target<10,key="ret_unknown") and target==10
    before,after,new,lost=retire_masks(r,age,months,mode,target,unk);a=r[new];b=r[lost]
    st.markdown(f"**قاعده مبنا:** ۶۵ سال سن و ۱۵ سال سابقه  |  **قاعده پیشنهادی:** {fa(age)} سال سن و {fa(years)} سال و {fa(extra)} ماه سابقه")
    if age==BASE_AGE and months==BASE_TEN: st.info("در حال حاضر آستانه‌های پیشنهادی برابر قاعده مبنا هستند؛ برای مشاهده اثر اصلاح، سن یا سابقه را در نوار کناری تغییر دهید.")
    metric_row([("کل بیمه‌پردازان منتخب",fmt(count(r))),("دارای شروط مبنا",fmt(count(r,before))),("تازه‌واجد شرایط",fmt(count(a))),("دارای شروط پس از اصلاح",fmt(count(r,after)))])
    metric_row([("از دست‌دهندگان شرایط",fmt(count(b))),("سهم سه دهک پایین از تازه‌واجدان",pct(low_share(a))),("دهک نامشخص در تازه‌واجدان",fmt(count(a,a.decile==0)))])
    if not count(r): st.warning("در ترکیب انتخابی هیچ مشاهده‌ای وجود ندارد.")
    st.caption("تنها احراز شروط سنی و سابقه‌ای؛ نه برقراری قطعی مستمری، اثر رفتاری، یا هزینه مالی. در حالت هدفمند، قاعده فعلی برای افراد خارج از گروه هدف حفظ می‌شود.")
    distribution(r,a,"توزیع دهکی تازه‌واجدان شرایط","کل بیمه‌پردازان منتخب","تازه‌واجدان شرایط",
        "کل بیمه‌پردازان منتخب شامل اعضای اصلی فعال و غیرفعال با سن و سابقه معتبر، پس از اعمال فیلترهای شغل، جنسیت و وضعیت بیمه‌ای و پیش از اعمال اصلاح است. تازه‌واجدان شرایط زیرمجموعه‌ای از این جمعیت‌اند.",
        b if mode=="replace" else None)
    if count(a)>0:
        if len(jobs)>1:
            st.subheader("ترکیب شغلی تازه‌واجدان")
            v=a.groupby("job_group").n.sum().reindex(jobs,fill_value=0).rename(index=JOB)
            bars([("تازه‌واجدان",v)])
        if len(stat)>1:
            st.subheader("وضعیت بیمه‌ای تازه‌واجدان")
            v=a.groupby("status").n.sum().reindex(stat,fill_value=0).rename(index=STATUS)
            bars([("تازه‌واجدان",v)])
    st.subheader("حساسیت تعداد تازه‌واجدان به ترکیب سن و سابقه")
    st.caption("با ثابت نگه‌داشتن فیلترهای جامعه و نوع اصلاح؛ مقدار هر خانه با همان تعریف تازه‌واجدان محاسبه می‌شود.")
    av=list(range(max(18,age-5),min(90,age+5)+1))
    tv=list(range(max(0,years-5),min(30,years+5)+1))
    # Aggregate first to keep the sensitivity matrix responsive.
    slim=r.groupby(["age","tenure","decile"],as_index=False).n.sum()
    z=[]
    for aa in av:
        rr=[]
        for yy in tv:
            _,_,nn,_=retire_masks(slim,aa,yy*12+extra,mode,target,unk);rr.append(count(slim,nn))
        z.append(rr)
    xlabels=[fa(y) for y in tv]; ylabels=[fa(y) for y in av]
    f=go.Figure(go.Heatmap(x=xlabels,y=ylabels,z=z,colorscale=[[0,"#EDF4F3"],[1,TEAL]],zmin=0,zmax=max(1,max(max(v) for v in z)),xgap=1,ygap=1,hovertemplate="سن: %{y}<br>سابقه: %{x}<br>نفر: %{z:,.0f}<extra></extra>",colorbar=dict(title="نفر")))
    # Category axes fill the entire chart; no zero-based range for ages.
    f.update_xaxes(type="category",categoryorder="array",categoryarray=xlabels,title=rli("حداقل سال سابقه"))
    f.update_yaxes(type="category",categoryorder="array",categoryarray=ylabels,title=rli("حداقل سن بازنشستگی"))
    f.add_scatter(x=[fa(years)],y=[fa(age)],mode="markers",marker=dict(symbol="square-open",size=28,color=ORANGE,line=dict(width=3,color=ORANGE)),showlegend=False,hoverinfo="skip")
    if extra: st.caption(f"در همه خانه‌ها {fa(extra)} ماه به سال سابقه اضافه شده است؛ کادر نارنجی گزینه انتخابی را نشان می‌دهد.")
    else: st.caption("کادر نارنجی گزینه انتخابی مخاطب را نشان می‌دهد.")
    chart(f,440)
    with st.expander("روش‌شناسی و کنترل کیفیت"):
        st.write("سن کامل در خرداد ۱۴۰۵؛ سابقه برحسب ماه ثبت‌شده. هر فرد فقط یک بار شمارش شده است. اعضای اصلی فعال و غیرفعال با سن و سابقه معتبر؛ بازنشستگان و موارد نامعتبر خارج‌اند. گروه کشاورزان و گروه‌های وابسته شامل کشاورزی، دامداری، عشایر و صیادی است.")

else:
    st.title("تغییر سقف سنی ورود به بیمه‌پردازی")
    st.caption("دامنه اثر اصلاح بر کشاورزان شاغل کشور و تحلیل تکمیلی توزیع رفاهی افراد فاقد عضویت اصلی صندوق")
    st.sidebar.divider();st.sidebar.subheader("قاعده پذیرش")
    old=st.sidebar.slider("سقف سنی مبنا",18,90,50)
    new=st.sidebar.slider("سقف سنی پیشنهادی",18,110,60)
    if st.sidebar.checkbox("حذف سقف سنی"): new=110
    st.sidebar.subheader("تحلیل تکمیلی رفاه")
    st.sidebar.caption("این فیلترها صرفاً بخش پایگاه رفاه را تغییر می‌دهند و بر برآورد ملی کشاورزان اثر ندارند.")
    links=st.sidebar.multiselect("وضعیت عضویت در صندوق",list(LINK),default=["no_record","dependent"],format_func=LINK.get)
    e=e[e.fund_link.isin(links)]
    # Codes deliberately shown raw: verify metadata before mapping a code to uncovered.
    with st.sidebar.expander("فیلترهای تکمیلی رفاهی"):
        st.caption("برای استفاده تخصصی؛ مقادیر کدگذاری‌شده پایگاه رفاه بدون تفسیر نمایش داده می‌شوند.")
        for col,label in [("residence","محل سکونت (کد)"),("social_code","بیمه اجتماعی (کد)"),("retired_code","بازنشستگی اصلی (کد)"),("employed_code","اشتغال (کد)")]:
            values=sorted(e[col].astype(str).unique())
            selected=st.multiselect(label,values,default=values,format_func=lambda x:"نامشخص" if x=="unknown" else fa(x),key=col)
            e=e[e[col].astype(str).isin(selected)]
    target=st.sidebar.slider("حداکثر دهک هدف",1,10,10,key="entry_target")
    unknown=st.sidebar.checkbox("دهک نامشخص نیز لحاظ شود",value=True,disabled=target<10,key="entry_unk") and target==10
    e=e[e.decile.between(1,target)|((e.decile==0)&unknown)]
    before,after,gain,loss=age_masks(e,old,new);a=e[gain];b=e[loss];changed=e[gain|loss]
    st.markdown(f"**سقف مبنا:** {fa(old)} سال  |  **سقف پیشنهادی:** {'بدون سقف' if new==110 else fa(new)+' سال'}")
    st.subheader("برآورد ملی کشاورزان شاغل")
    lb,la,lg,ll=age_masks(l,old,new)
    lnew=l[lg]; lout=l[ll]
    st.caption(f"طرح آمارگیری نیروی کار، سال {fa(int(l.year.iloc[0]))}؛ کشاورزان شاغل ۱۸ ساله و بیشتر با سن معتبر. برآورد وزن‌دار و مستقل از فیلترهای رفاه؛ این ارقام جمعیت واجد شرط سنی هستند، نه تعداد فاقدان بیمه یا ثبت‌نام آینده.")
    metric_row([("کل کشاورزان شاغل بزرگسال",fmt(l.n.sum())),
                ("در دامنه سنی مبنا",fmt(l.loc[lb,"n"].sum())),
                ("در دامنه سنی پیشنهادی",fmt(l.loc[la,"n"].sum()))])
    metric_row([("تازه در دامنه پذیرش",fmt(lnew.n.sum())),
                ("خارج‌شده از دامنه",fmt(lout.n.sum())),
                ("سهم افراد متأثر از کل کشاورزان",pct(100*l.loc[lg|ll,"n"].sum()/l.n.sum()))])
    st.markdown("**توزیع سنی کشاورزان شاغل و دامنه اثر اصلاح**")
    lf=go.Figure()
    for mask,label,color in [(~(lg|ll),"سایر سنین",GRAY),(lg,"تازه در دامنه پذیرش",TEAL),(ll,"خارج‌شده از دامنه",ORANGE)]:
        if not mask.any(): continue
        lf.add_bar(x=l.loc[mask,"age"],y=l.loc[mask,"n"],name=rli(label),marker_color=color,hovertemplate="سن: %{x}<br>برآورد: %{y:,.0f} نفر<extra></extra>")
    lf.add_vline(x=old+.5,line_dash="dash",line_color=BLUE,line_width=1.5)
    if new!=old and new<110:
        lf.add_vline(x=new+.5,line_dash="dash",line_color=TEAL,line_width=1.5)
    lf.update_layout(barmode="overlay",bargap=.12)
    lf.update_xaxes(title=rli("سن (سال)"),tickmode="array",tickvals=list(range(20,101,5)),ticktext=[fa(v) for v in range(20,101,5)])
    lf.update_yaxes(title=rli("تعداد برآوردی (نفر)"))
    chart(lf,420,zero_y=True)
    st.caption("خط‌چین آبی سقف مبنا و خط‌چین سبز سقف پیشنهادی را نشان می‌دهد؛ در حالت حذف سقف یا یکسان بودن دو سقف، خط دوم نمایش داده نمی‌شود.")
    if float(lnew.n.sum())>0:
        st.subheader("پیامد تغییر سقف ورود برای سن احراز بازنشستگی")
        st.caption("برآورد صرفاً برای کشاورزانی است که در اثر افزایش سقف وارد دامنه سنی پذیرش می‌شوند. سن فرضی ورود برابر سن کامل فعلی، سابقه قبلی صفر و بیمه‌پردازی از همین سن است.")
        c=st.columns(4)
        ret_age=c[0].number_input("حداقل سن مسیر پیشنهادی",18,90,65)
        ret_year=c[1].number_input("حداقل سال سابقه",0,30,15)
        density=c[2].slider("ماه بیمه‌پردازی در سال",1,12,12)
        horizon=c[3].slider("احراز شروط تا سن",55,100,70)
        xmin=int(lnew.age.min()); xmax=int(lnew.age.max())
        ages=np.arange(xmin,xmax+1)
        line_mode="lines+markers" if len(ages)==1 else "lines"
        base=age_at_qualification(ages,65,180,density,"replace")
        prop=age_at_qualification(ages,ret_age,ret_year*12,density,"add")
        f=go.Figure()
        if np.allclose(base,prop):
            f.add_scatter(x=ages,y=base,mode=line_mode,name=rli("قاعده مبنا و پیشنهادی (یکسان)"),line=dict(color=TEAL,width=3))
        else:
            f.add_scatter(x=ages,y=base,mode=line_mode,name=rli("قاعده مبنا"),line=dict(color=BLUE,width=3,dash="dash"))
            f.add_scatter(x=ages,y=prop,mode=line_mode,name=rli("با افزودن مسیر پیشنهادی"),line=dict(color=TEAL,width=3))
        f.add_hline(y=horizon,line_dash="dash",line_color=ORANGE)
        f.update_xaxes(title=rli("سن فرضی ورود"),range=[xmin-.5,xmax+.5])
        f.update_yaxes(title=rli("نخستین سن احراز شرط"),range=[min(float(prop.min()),horizon)-2,max(float(base.max()),horizon)+2])
        chart(f)
        t0=age_at_qualification(lnew.age,65,180,density,"replace")<=horizon
        t=age_at_qualification(lnew.age,ret_age,ret_year*12,density,"add")<=horizon
        total=lnew.n.sum()
        st.markdown("**کشاورزان شاغل تازه در دامنه پذیرش (برآورد ملی)**")
        metric_row([("احراز تا سن انتخابی با قاعده مبنا",fmt(lnew.loc[t0,"n"].sum())),
                    ("احراز تا همان سن با افزودن مسیر پیشنهادی",fmt(lnew.loc[t,"n"].sum()))])
        metric_row([("سهم احرازکنندگان با قاعده مبنا",pct(100*lnew.loc[t0,"n"].sum()/total)),
                    ("سهم احرازکنندگان با افزودن مسیر",pct(100*lnew.loc[t,"n"].sum()/total))])
    else:
        st.info("در این سناریو کشاورزی به دامنه سنی پذیرش اضافه نمی‌شود؛ شبیه‌سازی احراز بازنشستگی برای تازه‌واردان موضوعیت ندارد.")
    st.divider()
    st.subheader("تحلیل تکمیلی پایگاه رفاه (غیرمختص کشاورزان)")
    st.caption("جمعیت این بخش، بزرگسالان فاقد عضویت اصلی ثبت‌شده در صندوق با فیلترهای انتخابی است. شغل آنان لزوماً کشاورزی نیست و وضعیت پوشش سایر بیمه‌ها نیز لزوماً معلوم نیست. ارقام این بخش قابل جمع یا مقایسه مستقیم با برآورد ملی کشاورزان نیستند.")
    metric_row([("کل افراد منتخب پایگاه رفاه",fmt(count(e))),("در دامنه سنی مبنا",fmt(count(e,before))),("تازه در دامنه پذیرش",fmt(count(a))),("خارج‌شده از دامنه",fmt(count(b)))])
    metric_row([("در دامنه سنی جدید",fmt(count(e,after))),("سهم سه دهک پایین از افراد متأثر",pct(low_share(changed))),("دهک نامشخص در افراد متأثر",fmt(count(changed,changed.decile==0)))])
    distribution(e,changed,"توزیع دهکی افراد متأثر در پایگاه رفاه","کل افراد منتخب پایگاه رفاه","افراد متأثر در پایگاه رفاه",
        "کل جمعیت منتخب پایگاه رفاه شامل همه افراد بزرگسالِ واجد فیلترهای انتخابی پیش از اعمال سقف سنی است؛ افراد متأثر کسانی هستند که به‌دلیل تغییر سقف، به دامنه سنی پذیرش اضافه یا از آن خارج می‌شوند.")
    with st.expander("تعریف جامعه و محدودیت‌ها"):
        st.write("این تحلیل به جامعه تحت پوشش داده‌های پایگاه رفاه محدود است و نماینده کل جمعیت کشور نیست. افراد دارای عضویت اصلی ثبت‌شده در صندوق، از جامعه هدف ورود کنار گذاشته شده‌اند. پوشش تبعی به معنای بیمه‌پردازی اصلی نیست. شغل و فقدان سایر پوشش‌های بیمه اجتماعی برای همه افراد قابل احراز نیست؛ بنابراین این ارقام صرفاً دامنه بالقوه تغییر قاعده سنی را نشان می‌دهند.")

