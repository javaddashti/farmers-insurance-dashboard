"""Build aggregate-only dashboard inputs locally; never exports IDs."""
import argparse, json, os
from pathlib import Path
import tempfile
import duckdb
import pandas as pd
import numpy as np

ROOT = Path(os.environ.get("RURAL_PROJECT_DIR", r"D:\PHD\Research_Projects\Social_Security"))
DEFAULT = ROOT / "raw_data" / "order_14040331_T635_output_DashtiManesh_roosta.parquet"
HERE = Path(__file__).resolve().parent
LFS_AGGREGATE = ROOT / "figures_policy_rules_LFS_L01_L08" / "chart_data" / "L00_aggregate_cells.dta"
LFS_PANEL = Path(r"D:\Data\LFS\Results\LFS_agriculture_confirmed_panel.dta")
WORKER="کارگر.*کشاور|کارگر.*مزرعه|کارگر.*باغ|مزدبگیر.*کشاور|کارکن.*کشاور"
STRICT="کشاورز|زراعت|زراعی|باغدار|باغبان|بهره[ ]*بردار[ ]*کشاور|مزرعه[ ]*دار|کشتکار|برنجکار|گندمکار|پنبه[ ]*کار|پسته[ ]*کار|نخلدار"
LIVESTOCK="دامدار|دامداری|دامپرور|دام[ ]*پرور|گاودار|گوسفنددار|پرورش[ ]*دام|مرغدار|طیور|زنبوردار|نوغاندار"
NOMAD="عشایر|عشایری"
FISH="صیاد|صیادی|ماهیگیر|ماهی[ ]*گیر|شیلات|آبزی[ ]*پرور"
INACTIVE="غیر[ ]*فعال|منفصل|تعلیق|قطع"
PENSION="مستمری|سالمند|پیری|بازنشست|پیش[ ]*از[ ]*موعد|بازماند|فوت|متوف|از[ ]*کار[ ]*افت|کارافتاد"
def lit(x): return "'" + str(x).replace("'","''") + "'"
def norm(x):
    v=f"TRIM(REPLACE(REPLACE(REPLACE(REPLACE(CAST(\"{x}\" AS VARCHAR),'ي','ی'),'ك','ک'),'‌',' '),'ـ',''))"
    return f"CASE WHEN LOWER({v}) IN ('','-','_','null','nan','none','نامشخص') THEN NULL ELSE {v} END"
def num(x):
    return f"TRY_CAST(REPLACE(REPLACE(TRANSLATE({norm(x)},'۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩','01234567890123456789'),',',''),'٬','') AS DOUBLE)"
def match(x,p): return f"REGEXP_MATCHES(COALESCE({x},''),{lit(p)})"
def same(x): return f"CASE WHEN MIN({x})=MAX({x}) THEN MAX({x}) END AS {x}"
def prepare(path, out, memory="3GB", threads=2):
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="farm_dashboard_") as tmp:
        c=duckdb.connect()
        c.execute(f"SET memory_limit={lit(memory)}; SET threads={int(threads)}; SET temp_directory={lit(tmp)}; SET preserve_insertion_order=false")
        src=f"read_parquet({lit(path)})"
        cols=set(c.execute(f"DESCRIBE SELECT * FROM {src}").df().column_name)
        required={"id","age","decile","vaziyat","vaziat","shoghl","mahsabeghe"}
        if not required<=cols: raise ValueError(f"Missing required columns: {sorted(required-cols)}")
        optional=lambda x: norm(x) if x in cols else "NULL"
        age,ten,dec=map(num,["age","mahsabeghe","decile"])
        jobs="CASE "+" ".join(f"WHEN {match('job',p)} THEN '{k}'" for k,p in [("worker",WORKER),("strict",STRICT),("livestock",LIVESTOCK),("nomad",NOMAD),("fish",FISH)])+" WHEN job IS NULL THEN 'unknown' ELSE 'other' END"
        print("Reading selected columns and deduplicating principals...",flush=True)
        c.execute(f"""CREATE TEMP VIEW source AS SELECT NULLIF({norm('id')},'0') pid,
             {norm('vaziyat')} AS role, {norm('vaziat')} AS status_raw, {norm('shoghl')} job,
             CASE WHEN {age} BETWEEN 0 AND 110 THEN {age} END age,
             CASE WHEN {ten} BETWEEN 0 AND 600 AND {ten}=FLOOR({ten}) THEN CAST({ten} AS INTEGER) END tenure,
             CASE WHEN {dec} BETWEEN 1 AND 10 AND {dec}=FLOOR({dec}) THEN CAST({dec} AS INTEGER) END decile,
             {optional('jensiat')} fund_sex,{optional('urban')} residence,
             {optional('social_security')} social_code,{optional('retired_asli')} retired_code,
             {optional('employed')} employed_code,{optional('shorobime')} entry_date,
             {optional('shomarebime_hashed')} fund_number
             FROM {src}""")
        c.execute(f"""CREATE TEMP TABLE principals AS WITH b AS (
           SELECT pid,age,tenure,decile,
            CASE WHEN {match('status_raw',PENSION)} THEN 'pension'
                 WHEN {match('status_raw',INACTIVE)} THEN 'inactive'
                 WHEN {match('status_raw','فعال')} THEN 'active' ELSE 'unknown' END status,
            {jobs} job_group,
            CASE WHEN fund_sex='زن' THEN 'female' WHEN fund_sex='مرد' THEN 'male' ELSE 'unknown' END sex
           FROM source WHERE pid IS NOT NULL AND {match('role','اصلی')} AND NOT {match('role','تبعی')}
           ) SELECT pid, {','.join(same(x) for x in ['age','tenure','decile','status','job_group','sex'])} FROM b GROUP BY pid""")
        retirement=c.execute("""SELECT FLOOR(age)::INT age,tenure,COALESCE(decile,0)::INT decile,
             COALESCE(job_group,'unknown') job_group,status,COALESCE(sex,'unknown') sex,COUNT(*)::BIGINT n
             FROM principals WHERE status IN ('active','inactive') AND age BETWEEN 18 AND 110 AND tenure IS NOT NULL
             GROUP BY ALL ORDER BY age,tenure,decile,job_group,status,sex""").df()
        qc=c.execute("""SELECT COUNT(*) principals,COUNT(*) FILTER(WHERE status IN ('active','inactive')) active_inactive,
           COUNT(*) FILTER(WHERE status IN ('active','inactive') AND (age IS NULL OR age<18 OR tenure IS NULL)) excluded_invalid_age_tenure
           FROM principals""").df().iloc[0].to_dict()
        c.execute("DROP TABLE principals")
        print("Preparing welfare entry universe (all observed people, not national coverage)...",flush=True)
        # Any principal record excludes a person from entry candidates. Dependents kept separate.
        # Missing role + no fund markers is a lack of record in this extract, not proof of no insurance.
        columns=['age','decile','residence','social_code','retired_code','employed_code']
        c.execute(f"""CREATE TEMP TABLE welfare AS SELECT pid,{','.join(same(x) for x in columns)},
             BOOL_OR(COALESCE({match('role','اصلی')} AND NOT {match('role','تبعی')},FALSE)) is_primary,
             BOOL_OR({match('role','تبعی')}) is_dependent,
             BOOL_OR(role IS NOT NULL OR status_raw IS NOT NULL OR job IS NOT NULL OR entry_date IS NOT NULL OR fund_number IS NOT NULL OR tenure IS NOT NULL) has_marker
             FROM source WHERE pid IS NOT NULL GROUP BY pid""")
        entry=c.execute("""SELECT FLOOR(age)::INT age,COALESCE(decile,0)::INT decile,
          COALESCE(residence,'unknown') residence,COALESCE(social_code,'unknown') social_code,
          COALESCE(retired_code,'unknown') retired_code,COALESCE(employed_code,'unknown') employed_code,
          CASE WHEN is_dependent THEN 'dependent' WHEN NOT has_marker THEN 'no_record' ELSE 'uncertain' END fund_link,
          COUNT(*)::BIGINT n FROM welfare WHERE NOT is_primary AND age BETWEEN 18 AND 110
          GROUP BY ALL ORDER BY age,decile,fund_link""").df()
        qc.update(c.execute("""SELECT COUNT(*) welfare_people,
           COUNT(*) FILTER(WHERE NOT is_primary) nonprincipal_people,
           COUNT(*) FILTER(WHERE NOT is_primary AND (age IS NULL OR age<18)) nonprincipal_excluded_age
           FROM welfare""").df().iloc[0].to_dict())
        c.close()
    retirement.to_parquet(out/"retirement.parquet",index=False)
    entry.to_parquet(out/"entry.parquet",index=False)
    meta={"age_reference":"1405/03","demo":False,"quality":{k:int(v) for k,v in qc.items()},"optional_columns":{k:k in cols for k in ["urban","social_security","retired_asli","employed","jensiat"]}}
    (out/"metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Retirement universe:",int(retirement.n.sum()),"Welfare candidate universe:",int(entry.n.sum()))
def prepare_lfs(path,out,year=1403):
    """Use prior aggregate cells or the harmonised employed-person LFS panel."""
    path=Path(path)
    if path.suffix.lower()==".dta":
        with pd.io.stata.StataReader(path) as reader:
            fields=set(reader.variable_labels())
        if {"year","definition","a","pop"}.issubset(fields):
            f=pd.read_stata(path,columns=["year","definition","a","pop"],convert_categoricals=False)
            f=f[(f.year==year)&(f.definition==1)&f.a.between(18,100)].copy()
            f=f.rename(columns={"a":"age","pop":"n"})[["age","n"]]
        elif {"year","age","pw","farmer_occupation"}.issubset(fields):
            f=pd.read_stata(path,columns=["year","age","pw","farmer_occupation"],convert_categoricals=False)
            f=f[(f.year==year)&(f.farmer_occupation==1)&f.age.between(18,100)&(f.age%1==0)&(f.pw>0)&np.isfinite(f.pw)].copy()
            f=f.rename(columns={"pw":"n"})[["age","n"]]
        else:
            raise ValueError("LFS requires aggregate cells (year, definition, a, pop), or harmonised employed-person panel (year, age, pw, farmer_occupation).")
    else:
        f=pd.read_csv(path)
        if "year" in f: f=f[f.year==year]
        f=f[["age","n"]]
    f=f.apply(pd.to_numeric,errors="raise")
    if f.empty or not np.isfinite(f.to_numpy()).all() or (f.n<0).any() or (~f.age.between(18,100)).any() or (f.age%1!=0).any():
        raise ValueError("Invalid LFS age/count; check reference year and the age coding.")
    f=f.groupby("age").n.sum().reindex(range(18,101),fill_value=0).rename_axis("age").reset_index()
    if f.n.sum()<=0: raise ValueError("No valid LFS observations.")
    f["year"]=year; out.mkdir(parents=True,exist_ok=True)
    temp=out/"lfs_age.tmp.csv"; f.to_csv(temp,index=False);temp.replace(out/"lfs_age.csv")
    print("LFS estimated population:",round(f.n.sum()))
def valid_existing_lfs(path,year):
    if not path.is_file():return False
    try:
        f=pd.read_csv(path)
        return (not f.empty and {"age","n","year"}.issubset(f.columns) and
                np.isfinite(f[["age","n","year"]].to_numpy(dtype=float)).all() and
                f.year.eq(year).all() and f.age.between(18,100).all() and (f.age%1==0).all() and
                not f.age.duplicated().any() and (f.n>=0).all() and f.n.sum()>0)
    except (ValueError,OSError,TypeError):
        return False
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--merged",type=Path,default=DEFAULT);p.add_argument("--out",type=Path,default=HERE/"data")
    p.add_argument("--memory",default="3GB");p.add_argument("--threads",type=int,default=2)
    p.add_argument("--lfs",type=Path);p.add_argument("--lfs-year",type=int,default=1403);p.add_argument("--lfs-only",action="store_true")
    args=p.parse_args()
    # Resolve LFS first, so no successful partial run is reported as complete.
    existing=args.out/"lfs_age.csv"
    if args.lfs:
        prepare_lfs(args.lfs,args.out,args.lfs_year)
    elif valid_existing_lfs(existing,args.lfs_year):
        print("Using existing validated weighted LFS age distribution.")
    else:
        source=next((x for x in [LFS_AGGREGATE,LFS_PANEL] if x.is_file()),None)
        if source is None:
            p.error("LFS source unavailable. Provide --lfs or place the prepared lfs_age.csv in the data directory.")
        prepare_lfs(source,args.out,args.lfs_year)
    if not args.lfs_only: prepare(args.merged,args.out,args.memory,args.threads)
    print("Preparation completed.")
