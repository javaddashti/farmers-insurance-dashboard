import tempfile
from pathlib import Path
import pandas as pd
from model import *
from prepare_data import prepare,prepare_lfs
def test_model():
    d=pd.DataFrame({"age":[65,70,69,65,64,70,70],"tenure":[180,120,120,179,240,180,120],"decile":[1,2,3,4,5,0,0],"n":[1,2,3,4,5,6,7]})
    before,after,new,lost=retire_masks(d,70,120)
    assert count(d,before)==7
    assert count(d,new)==9 and count(d,lost)==0
    before,after,new,lost=retire_masks(d,70,120,"replace")
    assert count(d,lost)==1 and count(d,new)==9
    _,_,new,_=retire_masks(d,70,120,target=3,unknown_allowed=False)
    assert count(d,new)==2
    _,_,gain,loss=age_masks(d,65,70)
    assert count(d,gain)==18 and count(d,loss)==0
    assert age_at_qualification([60],70,120,12,"add")[0]==70
    assert age_at_qualification([60],68,144,12,"add")[0]==72
def test_prepare():
    rows=[
      (1,70,2,"اصلی","بیمه شده فعال","کشاورز","۱۲۰","مرد",0,1,0,1),
      (1,70,2,"اصلی","بیمه شده فعال","کشاورز","۱۲۰","مرد",0,1,0,1),
      (2,65,3,"اصلی","بیمه شده غیرفعال منفصل","دامدار","180","زن",1,1,0,1),
      (3,60,1,"تبعی",None,None,None,None,0,0,0,1),
      (4,55,4,None,None,None,None,None,1,0,0,1),
      (5,60,5,"اصلی","مستمری بگیر سالمندی","کشاورز","180","مرد",1,0,1,0),
      (6,70,9,"اصلی","بیمه شده فعال","کشاورز","120","مرد",0,0,0,0),
      (6,70,9,"اصلی","بیمه شده فعال","کشاورز","180","مرد",0,0,0,0),
      (7,55,1,None,"انتقال سوابق",None,None,None,1,0,0,1),
      (8,49,10,None,None,None,None,None,1,0,0,1),
      (9,55,0,None,None,None,None,None,1,0,0,1),
    ]
    with tempfile.TemporaryDirectory() as t:
        t=Path(t);f=t/"test.parquet";o=t/"data"
        pd.DataFrame(rows,columns="id age decile vaziyat vaziat shoghl mahsabeghe jensiat urban social_security retired_asli employed".split()).to_parquet(f)
        prepare(f,o,"512MB",2)
        r=pd.read_parquet(o/"retirement.parquet");e=pd.read_parquet(o/"entry.parquet")
        assert r.n.sum()==2 and e.n.sum()==5
        assert e.groupby("fund_link").n.sum().to_dict()=={"dependent":1,"no_record":3,"uncertain":1}
        _,_,nn,_=retire_masks(r,70,120);assert count(r,nn)==1
        cf=t/"lfs.csv";pd.DataFrame({"age":[55,60,60],"n":[5,12,8],"year":[1403,1403,1404]}).to_csv(cf,index=False)
        prepare_lfs(cf,o);assert pd.read_csv(o/"lfs_age.csv").n.sum()==17
if __name__=="__main__":
    test_model();test_prepare();print("All model and preprocessing checks passed.")
