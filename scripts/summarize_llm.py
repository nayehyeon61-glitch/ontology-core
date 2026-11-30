"""Tables for the LLM tendency-core runs: dev learning curve, generator benchmark, structure transfer, test scores.

    python scripts/summarize_llm.py runs/llm/pso_onto-llama_ll runs/llm/pso_llama_zs ... --eval runs/llm_eval_a runs/llm_eval_b
"""
import argparse
import csv
import json
import os

import numpy as np


def md(rows, head):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--eval", nargs="*", default=[], help="directories written by scripts/evaluate.py")
    a = ap.parse_args()
    out = []
    # learning curve on the dev year
    rows = []
    for r in a.runs:
        name = os.path.basename(r.rstrip("/"))
        m = list(csv.DictReader(open(os.path.join(r, "metrics.csv"))))
        s = json.load(open(os.path.join(r, "summary.json")))
        rows.append([name] + [m[i]["dev_score"] if i < len(m) else "" for i in range(1, 6)] +
                    [f"{s['final_dev_score']:.4f}", m[-1]["terms"], len(s.get("relations_learned", []))])
    out.append("### 검증 2016 기술 (리드·방정식·층 평균, 0 = persistence)\n")
    out.append(md(rows, ["run", "v001", "v002", "v003", "v004", "v005", "final (재인코딩)", "항 수", "학습된 관계"]))
    # generator benchmark: totals over rounds
    rows = []
    for r in a.runs:
        f = os.path.join(r, "generators.jsonl")
        if not os.path.exists(f):
            continue
        recs = [json.loads(l) for l in open(f)]
        name = os.path.basename(r.rstrip("/"))
        for g in sorted({x["generator"] for x in recs}):
            xs = [x for x in recs if x["generator"] == g]
            hits = sum(x["hits"] for x in xs)
            useful = sum(min(x["useful"], 12) for x in xs)
            mrr = np.mean([1 / x["rank_of_best"] for x in xs])
            found = np.mean([x["best_in_top"] / x["best"] if x["best"] > 0 else 1 for x in xs])
            rows.append([name, g, f"{hits}/{useful}", f"{hits / max(useful, 1):.2f}", f"{mrr:.3f}", f"{found:.2f}"])
    if rows:
        out.append("\n### 제안기 비교 (같은 상태에서, 방정식당 상위 12개, 라운드 2–5 합)\n")
        out.append(md(rows, ["run", "제안기", "유용한 후보 적중", "비율", "최고 후보 MRR", "상위 12개 최고 이득 / 전체 최고"]))
    # structure transfer
    rows = []
    for r in a.runs:
        s = json.load(open(os.path.join(r, "summary.json")))
        lo = s.get("leave_one_equation_out") or {}
        name = os.path.basename(r.rstrip("/"))
        for k in ("v001", "final"):
            if lo.get(k):
                v = lo[k]
                rows.append([name, k] + [f"{np.mean(v[e]):+.3f}" if e in v else "" for e in
                                         ["u", "v", "T", "q", "Phi", "t2m", "sp", "tcwv", "msl"]] +
                            [f"{np.mean([np.mean(x) for x in v.values()]):+.3f}"])
    if rows:
        out.append("\n### 방정식 하나 빼고 맞춘 readout으로 그 방정식의 계수를 zero-shot 예측 (검증 기술)\n")
        out.append(md(rows, ["run", "버전", "u", "v", "T", "q", "Φ", "t2m", "sp", "tcwv", "msl", "평균"]))
    # textbook layer: what the data did with the book's terms, and what the well-posedness gate refused
    rows, hrows = [], []
    for r in a.runs:
        s = json.load(open(os.path.join(r, "summary.json")))
        th = s.get("theory")
        if not th:
            continue
        name = os.path.basename(r.rstrip("/"))
        m = list(csv.DictReader(open(os.path.join(r, "metrics.csv"))))
        refused = sum(int(x.get("refused_ill_posed") or 0) for x in m)
        bt = th["book_terms"]
        rows.append([name, bt.get("Accepted", 0), bt.get("Retracted", 0), bt.get("Rejected", 0),
                     bt.get("Hypothesis", 0), refused, len(th["ill_posed"]), len(s.get("competency", {}))])
        for h in th["hypotheses"]:
            hrows.append([name, h["eq"], f"`{h['term']}`", h["status"], h["source"]])
    if rows:
        out.append("\n### 교재 항의 판정 (이론 층)\n")
        out.append(md(rows, ["run", "교재 항: 채택", "철회", "거부", "미판정", "well-posed 게이트가 거부한 제안",
                             "최종 버전의 위반", "답한 competency question"]))
        out.append("\n### 교재 가설별 결과\n")
        out.append(md(hrows, ["run", "방정식", "가설 항", "판정", "출처"]))
    if a.eval:
        # several scoring runs are merged: a model is listed once, at its first appearance
        sc, var = {}, {}
        for d in a.eval:
            for x in csv.DictReader(open(os.path.join(d, "scores.csv"))):
                sc.setdefault(x["model"], x)
            for x in csv.DictReader(open(os.path.join(d, "variables.csv"))):
                var.setdefault((x["variable"], x["model"]), x)
        rows = [[m] + [f"{float(x[f'nrmse_d{L}']):.4f}" for L in (1, 3, 5, 10)] +
                [f"{float(x['acc_d10']):.3f}", f"{float(x['activity_d10']):.2f}"] for m, x in sc.items()]
        out.append("\n### 테스트 2017 (초기장 119개): 64채널 nRMSE\n")
        out.append(md(rows, ["모델", "1일", "3일", "5일", "10일", "ACC 10일", "activity 10일"]))
        unit = {"z500": "m²/s², 9.81로 나누면 m", "t850": "K", "u850": "m/s", "t2m": "K", "msl": "hPa"}
        for v in dict.fromkeys(k[0] for k in var):
            rows = [[m] + [f"{float(x[f'd{L}']):.1f}" if v == "z500" else f"{float(x[f'd{L}']):.2f}"
                           for L in (1, 3, 5, 10)] for (vv, m), x in var.items() if vv == v]
            out.append(f"\n### 테스트 2017 면적 가중 RMSE: {v} ({unit.get(v, '')})\n")
            out.append(md(rows, ["모델", "1일", "3일", "5일", "10일"]))
    print("\n".join(out))


if __name__ == "__main__":
    main()
