# ontology-core

Tendency core를 ontology로 옮기고, 신경망 가중치가 아니라 **ontology 자체를 학습 상태로 삼는** 실험 저장소입니다
(Ontology-Native Learning, 설계서 `ontology_native_learning_experiment.pdf` v0.1).

이전 연구(`physical_guide_flowmatching`, 논문 "The Equation as an Input Feature")의 tendency core는 원시방정식
tendency G(x)를 고정 입력으로 받는 신경망이었습니다. 여기서는 G(x)의 물리식을 RDF/Turtle ontology로 표현하고,
그 ontology를 연산자로 컴파일해 쓰며, ERA5로 ontology(항과 계수)를 갱신합니다.

```
O_t (Turtle, 버전 관리)  →  고정 제안기(규칙 / ULTRA / LLM)  →  검증 게이트  →  O_{t+1} 커밋 또는 기각
```

## 구성

| 경로 | 내용 |
| --- | --- |
| `ontocore/onto.py` | ontology 스키마와 v000 (변수, 연산자, 인자, 항, 방정식; 차원·대칭·모양 공리) |
| `ontocore/compile.py`, `grid.py` | ontology 항을 격자 위 수치 연산으로 컴파일 (유한차분, ω 진단, 극 필터) |
| `ontocore/gate.py`, `ontology/shapes.ttl` | 검증 게이트: RDF 왕복, SHACL, OWL disjoint, 타입, 차원, 적도 대칭 |
| `ontocore/propose.py` | 후보 항 열거(탐색 공간)와 고정 제안기 (무작위, 규칙) |
| `ontocore/ultra_gen.py` | ULTRA 50g 고정 제안기 (ontology → 지식 그래프, CPU) |
| `ontocore/learn.py` | ERA5 증거(Gram 행렬), 계수 적합, 전진 선택, 철회 |
| `ontocore/forecast.py` | ontology에서 바로 예측(리드별 직접 예측, 진단용 RK4 롤아웃), RMSE / nRMSE / ACC |
| `scripts/fetch_era5.py` | WeatherBench2 공개 ERA5 5.625° 일평균 내려받기 |
| `scripts/run_onl.py` | 학습 루프: 보정 → 제안 → 게이트 → 버전 커밋 |
| `scripts/evaluate.py` | 테스트 2017 채점 (persistence, 기후값, 감쇠 대조, ontology 버전들) |
| `docs/results.md` | **결과: ERA5 4년 학습, 1/3/5/10일** |
| `runs/` | 실행 기록: 라운드별 ontology 스냅샷, 제안·검증 로그, 지표 |
| `ontology/v000.ttl` | 원시방정식 tendency core의 ontology (u, v, T, q 방정식 19개 항) |
| `docs/llm_core_design.md` | LLM이 tendency를 내는 구조의 설계와 인수인계 |
| `ontocore/transition_learn.py`, `ontocore/dynamics.py` | 학습되는 와도 전이와 ontology의 동역학 층 (`docs/dynamics_design.md`) |
| `ontocore/processes.py`, `scripts/grow_dynamics.py` | 전이에 붙는 후보 과정(개체)과 gate: 개체, 속성, 클래스를 예보 오차로 학습 (`docs/ontology_learning_design.md`) |
| `scripts/first_day_budget.py`, `scripts/first_day_local.py` | 첫날 오차의 진단(ontology 형식의 text)과 지역 보정 |
| `scripts/rank_dynamics_candidates.py`, `scripts/finetune_proposer.py` | LLM이 후보의 순서를 매김, 순위의 LoRA 미세조정 |
| `docs/results_growth.md` | **결과: 개체, 속성, 클래스의 학습과 단기 보정 (2026-12-01)** |

## 실험 설정 (이전 4년 실험과 동일)

- 자료: ERA5 일평균(00/06/12/18 UTC 평균), 학습 2012–2015, 검증 2016, 테스트 2017
- 초기장: 2017년 3일 간격 119개, 리드 1 / 3 / 5 / 10일
- 채널 64개: z, q, t, u, v × 12기압면 + t2m, sp, tcwv, msl (공개 5.625° 자료에 skt가 없어 65채널에서 하나 빠짐)
- 격자: 5.625° (32 × 64). 이전 논문의 본 실험은 1.5°였고 5.625°는 개발 실험 격자였습니다.

## 실행

```bash
pip install -r requirements.txt
python scripts/fetch_era5.py --years 2012 2013 2014 2015 2016 2017
python -m pytest -q
python scripts/run_onl.py --generator rules --out runs/rules
```
