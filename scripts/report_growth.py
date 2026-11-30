"""Tables of what the gate of the dynamics layer decided (scripts/grow_dynamics.py), as Markdown.

    python scripts/report_growth.py --gate runs/grow1/gate.json \
        --test runs/grow1_test_final/transition_test.json --control runs/grow1_test_final_control/transition_test.json \
        --before runs/transition_couple_test/transition_test.json
"""
import argparse
import json
import os

KO = {"orography": "지형 강제", "thermal": "층 두께의 열 감쇠", "friction": "지표 마찰", "diffusion": "층별 확산",
      "regions": "위도대별 이완", "moisture": "수증기 강제", "surface": "지표 온도 강제", "memory": "전날 오차로 하는 초기 보정",
      "cooling": "층 두께의 열 감쇠(스스로 커지지 않게 묶음)", "waves": "규모별 파동의 이동 속도"}
CLASS_KO = {"BoundaryForcing": "경계 강제", "ThermalForcing": "열 강제", "ScaleSelectiveDamping": "규모 선택 감쇠",
            "RegionalRelaxation": "지역별 이완", "InitialCorrection": "초기 보정", "WavePropagation": "파동의 전파"}


def numbers(name, num):
    """The learned numbers of a process, short."""
    def f(xs, n=2):
        return ", ".join(f"{x:.{n}f}" for x in xs)
    if name == "orography":
        return "세기 " + f(num["strength"]) + " (" + ", ".join(map(str, num["levels_hPa"])) + " hPa)"
    if name == "friction":
        return "감쇠율 " + f(num["rate_per_day"], 3) + " /일 (" + ", ".join(map(str, num["levels_hPa"])) + " hPa)"
    if name == "thermal":
        return "감쇠율 " + f(num["rate_per_day"], 3) + " /일"
    if name == "diffusion":
        return "계수의 배율 " + f(num["factor"])
    if name == "cooling":
        return "층의 이완율에 곱하는 배율 " + f(num["factor"])
    if name == "waves":
        return "; ".join(f"동서 파수 {lo}~{hi}: 동쪽으로 " + f([row[k] for row in num["speed_deg_per_day"]], 1) + " 도/일"
                         for k, (lo, hi) in enumerate(num["bands"]))
    if name == "regions":
        e = num.get("edges_deg") or num.get("edges")
        return "위도대 경계 " + f(e, 1) + "도" if e else ""
    if name in ("moisture", "surface", "memory"):
        return "세기 " + f(num["strength"]) + f", 소멸 시간 {num['fading_days']:.1f}일"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True)
    ap.add_argument("--test", default=None, help="transition_test.json of the model the gate chose")
    ap.add_argument("--control", default=None, help="transition_test.json of its control")
    ap.add_argument("--before", default=None, help="transition_test.json of the model before the growth")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    g = json.load(open(a.gate))
    L = []
    ent = [t for t in g["trials"] if t["kind"] == "entity"]
    leads = list(ent[0]["gain_by_lead"]) if ent else []
    L.append(f"대조(후보 없이 같은 걸음 수 {g['args']['steps']}): 2016년 점수 {g['control']['dev']:.4f} "
             f"(출발점 {g['control']['start']:.4f}). 점수는 섞은 예보가 설명하지 못한 분산이고 작을수록 좋습니다.\n")
    L.append("| 후보 개체 | 클래스 | 점수 | 대조보다 좋아진 정도 | " + " | ".join(f"{x}일" for x in leads)
             + " | 앞선 개체에 더했을 때 | 판정 |")
    L.append("|---|---|---|---|" + "---|" * len(leads) + "---|---|")
    for t in sorted(ent, key=lambda t: -t["gain"]):
        more = "" if "marginal_gain" not in t or not t.get("added_to") else f"{t['marginal_gain']:+.4f}"
        L.append(f"| `tc:forc_{t['candidate']}` {KO[t['candidate']]} | {CLASS_KO[t['class']]} | {t['dev']:.4f} | "
                 f"{t['gain']:+.4f} | " + " | ".join(f"{t['gain_by_lead'][x]:+.4f}" for x in leads)
                 + f" | {more} | " + ("**통과**" if t["admitted"] else "돌려보냄") + " |")
    L.append("")
    for t in sorted(ent, key=lambda t: -t["gain"]):
        try:
            txt = numbers(t["candidate"], t["numbers"])
        except (KeyError, TypeError):
            txt = ""
        L.append(f"- `tc:forc_{t['candidate']}`: {t['reason']}" + (f". 학습된 수치: {txt}" if txt else ""))
    L.append("")
    lay = [t for t in g["trials"] if t["kind"] == "class"]
    if lay:
        L.append("| 층의 클래스 수 | 수치의 개수 | 점수(각 층이 한 클래스) | 대조와의 차이 | 학습된 경계(hPa) | 구성원 | 판정 |")
        L.append("|---|---|---|---|---|---|---|")
        for t in lay:
            K = t["classes"]
            L.append(f"| {K} | {3 * K - 1} (전에는 24) | {t['dev']:.4f} | {t['gain']:+.4f} | "
                     + ", ".join(f"{x:.0f}" for x in t["edges_hPa"]) + " | "
                     + " / ".join(" ".join(map(str, m)) for m in t["members"]) + " | "
                     + ("**통과**" if t["admitted"] else "돌려보냄") + " |")
        L.append("")
    f = g.get("final")
    if f:
        L.append(f"함께 학습({g['args']['final_steps']}걸음, 같은 길이의 대조와 비교):\n")
        L.append("| 모형 | 개체 | 층의 클래스 | 2016년 점수 | 대조 | 좋아진 정도 | 판정 |")
        L.append("|---|---|---|---|---|---|---|")
        for t in g.get("final_tried", [f]):
            L.append(f"| {t.get('name', 'final')} | " + (", ".join(t.get("entities", [])) or "없음") + " | "
                     + (str(t.get("layer_classes_n") or "없음")) + f" | {t['dev']:.4f} | {t['control']:.4f} | "
                     f"{t['gain']:+.4f} | " + ("**통과**" if t["admitted"] else "돌려보냄") + " |")
        L.append("")
        L.append("| 예보 기간 | " + " | ".join(f"{x}일" for x in f["by_lead"]) + " |")
        L.append("|---|" + "---|" * len(f["by_lead"]))
        L.append("| 택한 모형 | " + " | ".join(f"{f['by_lead'][x]:.4f}" for x in f["by_lead"]) + " |")
        L.append("| 대조 | " + " | ".join(f"{f['control_by_lead'][x]:.4f}" for x in f["by_lead"]) + " |")
        L.append("")
        if f.get("layer_classes"):
            lc = f["layer_classes"]
            L.append("| 층의 클래스 | 기압 범위의 구성원(hPa) | 변형 길이(km) | 이완 시간(일) |")
            L.append("|---|---|---|---|")
            for k, m in enumerate(lc["members"]):
                L.append(f"| `tc:LayerClass_{k + 1}` | " + " ".join(map(str, m)) + f" | {lc['deformation_length_km'][k]:.0f} | "
                         f"{lc['relaxation_time_days'][k]:.1f} |")
            L.append("")
    rows = [(n, p) for n, p in (("이전(결합까지 학습)", a.before), ("같은 길이의 대조", a.control), ("gate가 택한 모형", a.test))
            if p and os.path.exists(p)]
    if rows:
        L.append("2017년 시험(초기일 119개), 1/3/5/10일 RMSE:\n")
        L.append("| 모형 | Z500 (m2/s2) | T850 (K) | U850 (m/s) | T2m (K) | msl (hPa) | nRMSE |")
        L.append("|---|---|---|---|---|---|---|")
        clim = None
        for n, p in rows:
            d = json.load(open(p))
            clim = clim or d
            for key, tag in (("P+D+T", ""), ("P+D+T by scale", ", 규모별 가중")):
                if key not in d["rmse"]:
                    continue
                r = d["rmse"][key]
                L.append(f"| {n}{tag} | " + " | ".join(
                    "/".join(f"{x:.{k}f}" for x in r[v]) for v, k in (("z500", 1), ("t850", 2), ("u850", 2), ("t2m", 2),
                                                                     ("msl", 2)))
                    + " | " + "/".join(f"{x:.4f}" for x in d["nrmse"][key]) + " |")
        r = clim["rmse"]["climatology"]
        L.append("| 기후값 | " + " | ".join("/".join(f"{x:.{k}f}" for x in r[v]) for v, k in
                                       (("z500", 1), ("t850", 2), ("u850", 2), ("t2m", 2), ("msl", 2)))
                 + " | " + "/".join(f"{x:.4f}" for x in clim["nrmse"]["climatology"]) + " |")
    txt = "\n".join(L) + "\n"
    if a.out:
        open(a.out, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
