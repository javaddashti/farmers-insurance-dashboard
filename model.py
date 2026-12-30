"""Pure aggregation functions, inputs already count-weighted."""
from __future__ import annotations
import numpy as np
import pandas as pd
BASE_AGE=65; BASE_TEN=180
FARMER=["strict","livestock","nomad","fish"]
PRESETS=[("مسیر اول",70,120),("مسیر دوم",68,144),("مسیر سوم",65,120)]
def eligible(df,age,months): return (df.age>=age)&(df.tenure>=months)
def retire_masks(df,age,months,mode="add",target=10,unknown_allowed=True):
    before=eligible(df,BASE_AGE,BASE_TEN)
    permitted=df.decile.between(1,target)|((df.decile==0)&unknown_allowed)
    rule=eligible(df,age,months)&permitted
    after=(before|rule) if mode=="add" else (rule|(before&~permitted))
    return before,after,after&~before,before&~after
def count(df,mask=None): return int(df.n.sum() if mask is None else df.loc[mask,"n"].sum())
def deciles(df):
    d=df.groupby("decile").n.sum().reindex(list(range(1,11))+[0],fill_value=0)
    return d
def low_share(df):
    known=count(df,df.decile.between(1,10));return (100*count(df,df.decile.between(1,3))/known if known else None)
def age_masks(df,old,new,minimum=18):
    a=df.age
    before=(a>=minimum)&(a<=old);after=(a>=minimum)&(a<=new)
    return before,after,after&~before,before&~after
def age_at_qualification(age,ret_age,months,density,mode="add"):
    # Complete ages treated as exact ages at hypothetical immediate joining.
    age=np.asarray(age,dtype=float)
    alt=np.maximum(ret_age,age+months/density)
    base=np.maximum(BASE_AGE,age+BASE_TEN/density)
    return np.minimum(base,alt) if mode=="add" else alt
def demo():
    # Deterministic fabricated data; used only when explicitly selected.
    rng=np.random.default_rng(42)
    n=16000
    r=pd.DataFrame({"age":rng.integers(30,85,n),"tenure":rng.integers(0,250,n),"decile":rng.integers(0,11,n),"job_group":rng.choice(FARMER+["worker","other"],n),"status":rng.choice(["active","inactive"],n),"sex":rng.choice(["female","male"],n),"n":rng.integers(1,6,n)})
    n=6000
    e=pd.DataFrame({"age":rng.integers(18,90,n),"decile":rng.integers(0,11,n),"residence":rng.choice(["0","1","unknown"],n),"social_code":rng.choice(["0","1","unknown"],n),"retired_code":rng.choice(["0","1","unknown"],n),"employed_code":rng.choice(["0","1","unknown"],n),"fund_link":rng.choice(["no_record","dependent","uncertain"],n),"n":rng.integers(1,15,n)})
    l=pd.DataFrame({"age":range(18,91),"n":rng.integers(500,5000,73),"year":1403})
    return r,e,l
