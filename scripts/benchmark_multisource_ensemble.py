"""Compare source-specific CatBoost/RF ensembles on chronological fraud holdouts.

Run from the repository root with local datasets and checkpoints provisioned.
The offline benchmark requires CatBoost and LightGBM.
Example: python -m scripts.benchmark_multisource_ensemble checkout paysim
"""

import argparse
import json
from pathlib import Path
from time import monotonic

from catboost import CatBoostClassifier
import joblib
from lightgbm import Booster, LGBMClassifier
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import OneHotEncoder

from scripts.benchmark_fraud import evaluate, file_sha256
from scripts.benchmark_transfer_history import threshold_at_fpr
from scripts.checkout_hybrid import checkout_ensemble_matrix
from scripts.ecommerce_checkout import checkout_matrix
from scripts.ecommerce_data import ecommerce_events
from scripts.fraud_features import PAYSIM_PRE_INPUTS, PAYSIM_TYPES, features, paysim_lightgbm_features

ROOT=Path("data/experiments")
OUT=ROOT/"multisource-ensemble-v1"
BUDGETS=(8,25,50)


def partition_validation(rows, time_column):
    times=rows[time_column]
    split=times.sort_values(kind="stable").iloc[len(times)//2-1]
    return rows.loc[times<=split],rows.loc[times>split]


def encoded_pair(train, rules):
    x=train.copy()
    cat=rules
    num=x.columns.difference(cat,sort=False).tolist()
    encoder=ColumnTransformer([
        ("num",SimpleImputer(strategy="median",keep_empty_features=True),num),
        ("cat",OneHotEncoder(max_categories=64,handle_unknown="infrequent_if_exist",
                            sparse_output=True,dtype=np.float32),cat),
    ],sparse_threshold=1.)
    return encoder.fit(x)


def train_models(x, y, workers, scale, extra_baseline=False):
    if hasattr(x,"tocsc"):
        x=x.tocsr().astype(np.float32)
    else:
        x=np.asarray(x,dtype=np.float32)
    before=monotonic()
    cat=CatBoostClassifier(iterations=380,depth=6,learning_rate=.068,l2_leaf_reg=12.,
        random_seed=42, thread_count=workers, allow_writing_files=False,verbose=False,
        scale_pos_weight=scale).fit(x,y)
    print(" CatBoost trained",round(monotonic()-before,1),flush=True)
    before=monotonic()
    forest=RandomForestClassifier(n_estimators=96,max_depth=14,min_samples_leaf=12,
        max_features="sqrt",class_weight={0:1.,1:scale},random_state=42,n_jobs=workers).fit(x,y)
    print(" Random Forest trained",round(monotonic()-before,1),flush=True)
    model={"catboost":cat,"random_forest":forest}
    if extra_baseline:
        p=LGBMClassifier(n_estimators=360,learning_rate=.06,num_leaves=29,min_child_samples=125,
            reg_lambda=10.,reg_alpha=.1,max_bin=191,scale_pos_weight=scale,
            verbose=-1,force_col_wise=True,deterministic=True,random_state=42,n_jobs=workers).fit(x,y)
        model["lightgbm"]=p.booster_.model_to_string()
    return model


def scoring(models, x, workers):
    if hasattr(x,"tocsr"):
        x=x.tocsr().astype(np.float32)
    else:
        x=np.asarray(x,dtype=np.float32)
    scores={"catboost":models["catboost"].predict_proba(x,thread_count=workers)[:,1],
            "new_random_forest":models["random_forest"].predict_proba(x)[:,1]}
    if "lightgbm" in models:
        scores["new_lightgbm"]=Booster(model_str=models["lightgbm"]).predict(x,num_threads=workers)
    return scores


def prior_rf(bundle,rows):
    x=bundle["preprocessing"].transform(features(rows,bundle.get("feature_profile",bundle["source"])))
    return bundle["random_forest"].predict_proba(x)[:,1]


def sample_paysim():
    rng=np.random.default_rng(98101)
    normal,fraud,val,test=[],[],[],[]
    cols=[*PAYSIM_PRE_INPUTS,"step","isFraud"]
    for rows in pd.read_csv("data/paysim.csv",usecols=cols,chunksize=250_000,float_precision="round_trip"):
        rows=rows.loc[rows["type"].isin(PAYSIM_TYPES)]
        tr=rows.loc[rows["step"]<=480]
        clean=tr.loc[tr.isFraud==0]
        normal.append(clean.iloc[np.flatnonzero(rng.random(len(clean))<.075)])
        fraud.append(tr.loc[tr.isFraud==1])
        val.append(rows.loc[(rows.step>480)&(rows.step<=600)])
        test.append(rows.loc[rows.step>600])
    train=pd.concat([pd.concat(normal,ignore_index=True).sample(n=120000,random_state=42),*fraud],ignore_index=True)
    return train,pd.concat(val,ignore_index=True),pd.concat(test,ignore_index=True)


def paysim_data(workers):
    train,val,test=sample_paysim()
    earlier,later=partition_validation(val,"step")
    old=joblib.load(ROOT/"paysim.joblib")
    v1=joblib.load(ROOT/"paysim-fraud-architecture-v1"/"paysim.joblib")
    v1_model=Booster(model_str=v1["model_text"])
    classifier=train_models(paysim_lightgbm_features(train),train.isFraud.to_numpy(),workers,7.)
    groups={"calibration_early":earlier,"calibration_late":later,"test":test}
    predictions={}
    for key,rows in groups.items():
        x=paysim_lightgbm_features(rows)
        predictions[key]={
            **scoring(classifier,x,workers),
            "checkpoint_original":prior_rf(old,rows),
            "checkpoint_lightgbm":v1_model.predict(x,num_threads=workers,validate_features=True),
        }
    # Additional frozen comparison under deliberately different simulated fraud frequencies and lookalikes.
    extra={}
    challenge=ROOT/"paysim-ceiling-v1"/"fresh_600k_replay"
    for name in ("original_fresh","expanded_fresh","stress_unseen"):
        path = challenge / f"{name}.csv"
        if not path.is_file():
            continue
        rows=pd.read_csv(path,float_precision="round_trip")
        x=paysim_lightgbm_features(rows)
        extra[name]=(rows.isFraud.to_numpy(),{
            **scoring(classifier,x,workers),
            "checkpoint_original":prior_rf(old,rows),
            "checkpoint_lightgbm":v1_model.predict(x,num_threads=workers,validate_features=True),
        })
    return {"label":"isFraud","train_count":len(train),"grouped":groups,"scores":predictions,"models":classifier,
            "fixed_original_thresholds":{"checkpoint_original":old["thresholds"]["random_forest"],
                                         "checkpoint_lightgbm":v1["threshold"]},
            "extra":extra,"data_path":"data/paysim.csv",
            "notes":"Transfers/cash-outs; only pre-transaction fields. New ensemble fitted on PaySim only; the family of existing alternative LightGBM also saw separately simulated cases in training."}


def fraud_ecommerce_data(workers):
    source=Path("data/Fraud_Data.csv")
    rows=pd.DataFrame.from_records(ecommerce_events(source,include_temporal_history=True))
    artifact=joblib.load(ROOT/"ecommerce.joblib")
    old_eval=json.loads((ROOT/"ecommerce_metrics.json").read_text())
    bounds=old_eval["split"]
    a,b=(pd.Timestamp(bounds[k]) for k in ("train_end_inclusive","validation_end_inclusive"))
    train=rows.loc[rows.purchase_time<=a]
    val=rows.loc[(rows.purchase_time>a)&(rows.purchase_time<=b)]
    test=rows.loc[rows.purchase_time>b]
    earlier,later=partition_validation(val,"purchase_time")
    def features_for(dataset):
        base=features(dataset,"ecommerce")
        for col in ("device_purchases_1h","device_purchases_24h","device_seconds_since_previous",
                    "ip_purchases_1h","ip_purchases_24h","ip_previous_purchases"):
            base[col]=np.log1p(pd.to_numeric(dataset[col],errors="coerce"))
        return base
    x=features_for(train)
    enc=encoded_pair(x,["traffic_source","browser"])
    models=train_models(enc.transform(x),train.isFraud.to_numpy(),workers,2.5)
    groups={"calibration_early":earlier,"calibration_late":later,"test":test}
    predictions={
        name:{**scoring(models,enc.transform(features_for(s)),workers),"checkpoint_original":prior_rf(artifact,s)}
        for name,s in groups.items()
    }
    return {"label":"isFraud","train_count":len(train),"grouped":groups,"scores":predictions,"models":models,
            "encoding":enc,"fixed_original_thresholds":{"checkpoint_original":artifact["thresholds"]["random_forest"]},
            "data_path":str(source),
            "notes":"New two-model ensemble uses strictly prior device and IP windows. The old Random Forest uses the existing narrower feature set."}


def ieee_data(workers):
    path=Path("data/external/ieee_cis_openml_46858.parquet")
    categorical=["ProductCD","card1","card2","card3","card4","card5","card6","addr1","addr2",
                 "P_emaildomain","R_emaildomain","DeviceType","DeviceInfo"]
    numeric=["TransactionAmt","dist1","dist2"]
    rows=pd.read_parquet(path,columns=["TransactionDT","isFraud",*categorical,*numeric])
    rows=rows.sort_values("TransactionDT",kind="stable",ignore_index=True)
    rows["isFraud"]=pd.to_numeric(rows["isFraud"],errors="raise").astype(np.int8)
    main_bounds=rows.TransactionDT.iloc[(np.array([.75,.85])*len(rows)).astype(int)-1]
    a,b=main_bounds.tolist()
    train=rows.loc[rows.TransactionDT<=a]
    val=rows.loc[(rows.TransactionDT>a)&(rows.TransactionDT<=b)]
    test=rows.loc[rows.TransactionDT>b]
    earlier,later=partition_validation(val,"TransactionDT")
    def features_for(data):
        result=data[numeric+categorical].copy()
        for c in numeric:
            result[c]=pd.to_numeric(result[c],errors="raise").astype(np.float32)
        for c in categorical:
            result[c]=result[c].astype(object).where(result[c].notna(),np.nan)
        seconds=pd.to_numeric(data["TransactionDT"],errors="raise").to_numpy(dtype=float)
        for period in (86400,604800):
            result[f"offset_sin_{period}"]=np.sin(2*np.pi*(seconds%period)/period)
            result[f"offset_cos_{period}"]=np.cos(2*np.pi*(seconds%period)/period)
        return result
    x=features_for(train)
    enc=encoded_pair(x,categorical)
    models=train_models(enc.transform(x),train.isFraud.to_numpy(),workers,3.,extra_baseline=True)
    groups={"calibration_early":earlier,"calibration_late":later,"test":test}
    predictions={k:scoring(models,enc.transform(features_for(r)),workers) for k,r in groups.items()}
    return {"label":"isFraud","train_count":len(train),"grouped":groups,"scores":predictions,"models":models,
            "encoding":enc,"fixed_original_thresholds":{},"data_path":str(path),
            "notes":"Anonymized Vesta transactions. Single LightGBM is trained on identical chronological training rows and current-event inputs; there is no saved production checkpoint for this schema."}


def checkout_data(workers):
    source=Path("data/external/ecommerce_fraud_umuttuygurr.csv")
    directory=ROOT/"checkout-ensemble-v1"
    report=json.loads((directory/"checkout_ensemble_report.json").read_text())
    checkpoint=joblib.load(ROOT/"checkout.joblib")
    bundle=joblib.load(directory/"checkout_ensemble_guarded.joblib")
    assert file_sha256(source)==report["sha256"]==checkpoint["evaluation"]["data_sha256"]
    raw=pd.read_csv(source)
    raw["transaction_time"]=pd.to_datetime(raw.transaction_time,utc=True)
    raw=raw.sort_values("transaction_time",kind="stable",ignore_index=True)
    a,b,c=(pd.Timestamp(report["split_ends_inclusive"][key]) for key in ("fit","blend","calibration"))
    groups={"calibration_early":raw.loc[(raw.transaction_time>a)&(raw.transaction_time<=b)],
            "calibration_late":raw.loc[(raw.transaction_time>b)&(raw.transaction_time<=c)],
            "test":raw.loc[raw.transaction_time>c]}
    old=checkpoint["comparison_models"]["random_forest"]
    lgb=Booster(model_str=checkpoint["model_text"])
    predictions={}
    for k,r in groups.items():
        x=checkout_matrix(bundle["layout"],r)
        rich=checkout_ensemble_matrix(bundle["layout"],r)
        outputs={"catboost":bundle["catboost"].predict_proba(rich,thread_count=workers)[:,1],
                 "new_random_forest":bundle["random_forest"].predict_proba(x)[:,1]}
        if k=="test":
            base=checkout_matrix(checkpoint,r)
            outputs["checkpoint_original"]=old.predict_proba(base)[:,1]
            outputs["checkpoint_lightgbm"]=lgb.predict(base,num_threads=workers)
        predictions[k]=outputs
    return {"label":"is_fraud","train_count":report["split_counts"]["fit"]["rows"],"grouped":groups,"scores":predictions,
            "models":None,"fixed_original_thresholds":{"checkpoint_original":checkpoint["threshold"],
            "checkpoint_lightgbm":checkpoint["threshold"],"fixed_60_40":bundle["threshold"]},
            "data_path":str(source),"notes":"Frozen 60/40 Checkout component checkpoints. The saved baseline trained through the 80% cut and is scored only on final test."}


def combination(scores, mode, w):
    c,r=scores["catboost"],scores["new_random_forest"]
    if mode=="probability":
        return w*c+(1-w)*r
    bound=lambda x:logit(np.clip(x,1e-7,1-1e-7))
    return expit(w*bound(c)+(1-w)*bound(r))


def determine_rule(labels, all_scores):
    def rank(mode,w):
        recalls=[]
        narrow=[]
        for key,y in labels.items():
            p=combination(all_scores[key],mode,w)
            for budget in BUDGETS:
                threshold=threshold_at_fpr(y,p,budget/10000)
                recall=float((p[y==1]>=threshold).mean())
                recalls.append(recall)
                if budget==8:
                    narrow.append(recall)
        return (float(np.mean(narrow)), min(narrow),float(np.mean(recalls)), -abs(w-.60))
    grid=[(mode,w) for mode in ("probability","log_odds") for w in (.15,.25,.35,.45,.55,.60,.65,.75,.85)]
    selected=max(grid,key=lambda x:rank(*x))
    return {"selected":{"mode":selected[0],"catboost_weight":selected[1]},
            "validation_ranking_for_fixed_60_40":rank("probability",.60),
            "validation_ranking_for_selected":rank(*selected)}


def same_false_positives(y, score, count, tie_break):
    order=np.lexsort((tie_break,-score))
    if not count < (y==0).sum():
        raise ValueError("Alert budget must be smaller than legitimate count")
    stop=np.flatnonzero(y[order]==0)[count]
    flags=np.zeros(len(y),dtype=bool)
    flags[order[:stop]]=True
    result=evaluate(y,flags)
    assert result["fp"]==count
    return result


def benchmark(source, fn, workers):
    d=fn(workers)
    groups=d["grouped"]
    labels={key:frame[d["label"]].to_numpy(dtype=np.int8) for key,frame in groups.items()}
    validation={k:labels[k] for k in ("calibration_early","calibration_late")}
    ytest=labels["test"]
    policy=determine_rule(validation,d["scores"])
    selected=policy["selected"]
    def augmented(s):
        return {**s,"fixed_60_40":combination(s,"probability",.60),
                "tuned_blend":combination(s,selected["mode"],selected["catboost_weight"])}
    scores={k:augmented(s) for k,s in d["scores"].items()}
    late=labels["calibration_late"]
    test=scores["test"]
    tie=np.random.default_rng(98112).permutation(len(ytest))
    metrics={}
    thresholds={}
    for name,p in test.items():
        metric={"average_precision":float(average_precision_score(ytest,p)), "operating":{}, "matched":{}}
        if name in d["fixed_original_thresholds"]:
            cutoff=d["fixed_original_thresholds"][name]
            result=evaluate(ytest,p>=cutoff)
            metric["checkpoint_saved_threshold"]={"threshold":cutoff,**result}
        for b in BUDGETS:
            budget=(int((ytest==0).sum())*b)//10000
            metric["matched"][str(b)]=same_false_positives(ytest,p,budget,tie)
            if name in scores["calibration_late"]:
                cal=scores["calibration_late"][name]
                cut=threshold_at_fpr(late,cal,b/10000)
                thresholds.setdefault(name,{})[str(b)]=cut
                metric["operating"][str(b)]={"threshold":cut,"validation":evaluate(late,cal>=cut),
                                             "test":evaluate(ytest,p>=cut)}
        metrics[name]=metric
    extra={}
    for name,(y,raw_preds) in d.get("extra",{}).items():
        scored=augmented(raw_preds)
        rng=np.random.default_rng(98114).permutation(len(y))
        cap=int((y==0).sum())*8//10000
        extra[name]={"count":len(y),"fraud":int(y.sum()),"matched":{k:same_false_positives(y,p,cap,rng) for k,p in scored.items()}}
    report={"dataset":source,"input":d["data_path"],"scope":d["notes"],
            "test_is_chronological":True,"train_fit_rows":d["train_count"],
            "counts":{k:{"rows":len(y),"fraud":int(y.sum())} for k,y in labels.items()},
            "policy":policy,"matching_fp_per_10000":BUDGETS,
            "matching_note":"Retrospective ranking diagnostics match false positive counts using test labels and seeded ties. Operational cutoffs were locked on the late validation window.",
            "metrics":metrics,"additional_shifted_synthetic_replays":extra}
    (OUT/f"{source}_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    if d["models"]:
        joblib.dump({"dataset":source,"models":d["models"],"encoding":d.get("encoding"),
                     "policy":policy["selected"],"thresholds":thresholds},OUT/f"{source}_ensemble.joblib",compress=3)
    print(source,report["counts"],policy["selected"],flush=True)
    for k,r in metrics.items():
        print(k, {b:(a["tp"],a["fp"]) for b,a in r["matched"].items()},
              {b:(a["test"]["tp"],a["test"]["fp"]) for b,a in r["operating"].items()},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    functions={"checkout":checkout_data,"paysim":paysim_data,"fraud_ecommerce":fraud_ecommerce_data,"ieee_vesta":ieee_data}
    parser.add_argument("datasets",nargs="+",choices=functions)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        benchmark(dataset,functions[dataset],args.workers)


if __name__=="__main__":
    main()
