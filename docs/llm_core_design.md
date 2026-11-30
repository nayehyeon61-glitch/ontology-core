# LLM tendency core: 설계와 인수인계 (2026-11-30)

감자님 결정(2026-11-30): **LLM이 예측 자체를 맡습니다. ontology를 입력받아 tendency를 출력하고, 그러면서
ontology를 수정합니다.** LLM 가중치는 학습하지 않고 ontology가 학습 상태입니다.

## 왜 별도 스레드인가

이 저장소의 첫 스레드는 `huggingface.co`가 막힌 환경에서 시작되어 모델을 받을 수 없었습니다. 그래서 그 스레드는
LLM 없는 ontology-only 기준선(이 문서의 "대조군")을 만들고, LLM core는 네트워크가 열린 환경에서 이어갑니다.

## 이미 있는 것 (그대로 쓸 수 있음)

- `Onto.v000()` / `Onto.load(ttl)`: ontology. `o.terms(eq)`가 항(인자 목록, 층별 계수)을 줍니다.
- `compile.Context(grid, Q, x, x_prev, clim).term(factors)`: 항 φ_k(x)의 격자 값 (B, 12 또는 1, H, W), SI 단위.
- `gate.check_hard(o, eq, factors)`, `gate.check_graph(o)`: 타입·차원·대칭, SHACL·OWL 검사.
- `propose.pool(o, eq)`: 게이트를 통과하는 후보 항 전체(방정식당 약 100–260개; 원시 조합 1만–2.3만 개에서 걸러짐).
- `learn.gram(data, Q, eq, feats, days)`: [항들, 목표 tendency]의 Gram 행렬. 계수 적합과 선택이 전부 이것으로 됩니다.
- `forecast.rollout / nrmse / acc / Blend`: 1/3/5/10일 예측과 채점. `data.Data`: ERA5, 기후값, 표준편차.
- `scripts/run_onl.py`: `--generator`에 제안기를 꽂는 자리 (`ontocore/llm_gen.py`의 `rank_llm(o, eq, cands, seed)`).

## 제안하는 구조

```
[ontology prefix: 방정식·항의 Turtle]  +  [상태 토큰]  →  고정 LLM  →  readout  →  a_k
tendency(x) = Σ_k a_k · φ_k(x)        φ_k = ontology에서 컴파일한 항
```

1. **L1: ontology → 연산자 (LLM forward 1회/버전, CPU에서 바로 가능)**
   직렬화한 ontology를 LLM에 넣고, 각 항의 토큰 위치 hidden state h_k를 뽑습니다. 계수는 모든 항이 공유하는
   readout으로 c_k = R·h_k. R은 Gram 행렬에서 ridge 닫힌 해로 구합니다(LLM을 역전파하지 않음).
   - 검증 1: 방정식 하나를 빼고 R을 맞춘 뒤 빠진 방정식의 계수를 예측 (LLM이 구조 지식을 옮기는가).
   - 검증 2: 후보 항 순위. 후보 트리플 `eq hasTerm term`의 조건부 로그우도와 |R·h_후보|로 순위를 매기고,
     Gram 증거로 구한 전수 탐색 순위와 비교 (MRR, Hits@k, 같은 예산에서의 최종 설명력).
   - 대조: Ontology-Llama 3.2 1B 대 일반 Llama 3.2 1B, prefix 순서 섞기, 관계 이름 익명화.
2. **L2: 상태 의존 가중치 (LLM forward 1회/표본)**
   상태를 거친 패치 토큰으로 넣어(예: 8×8 격자 패치, EOF 사영 후 선형 사상) a_k가 장소와 상태에 따라 바뀌게 합니다.
   ontology prefix는 KV 캐시로 한 번만 계산합니다. 먼저 CPU에서 forward 시간을 재고(토큰 32–128개), 어댑터를
   캐시한 특징 위의 ridge로 맞출지 역전파로 맞출지 정합니다.
3. **ontology 수정 루프**: LLM 제안 → 게이트 → 커밋 → prefix가 바뀜 → 다시 인코딩. `run_onl.py`의 루프를 그대로 씁니다.

## 평가 약속

학습 2012–2015, 검증 2016(선택·blend 가중치), 테스트 2017 초기장 119개, 리드 1/3/5/10일, 64채널 nRMSE와
z500 / t850 / u850 / t2m / msl RMSE. 테스트 연도는 학습 루프에서 읽지 않습니다. 대조군은 persistence, 기후값,
감쇠 persistence, ontology-only(LLM 없음).

## 알아 둘 것

- 일평균 5.625°에서 원시방정식 G(x)를 그대로(계수 ±1) 쓰면 1일 tendency 설명력이 음수입니다(-10 안팎). 계수를
  ERA5로 맞추면 0.09–0.15, 항을 더 배우면 0.3–0.4까지 올라갑니다.
- 학습된 1일 계수를 시간 적분하면 1시간 간격 RK4로도 2–3일 안에 발산합니다. 그래서 기준선은 리드별 계수로
  직접 예측합니다(`forecast.direct`, `learn.gram`이 1/3/5/10일 목표를 한 번에 계산). 기준선 결과와 대조군
  숫자는 `docs/results.md`에 있습니다 (규칙 제안기 ontology, 테스트 2017 nRMSE 0.3245 / 0.4897 / 0.5102 / 0.5222).
- 선행 연구("Are language models actually useful for time series forecasting?", Tan et al. 2024)는 고정 LLM
  백본의 이득이 작다고 보고합니다. 그래서 prefix 유무·모델 계열 대조가 결과 해석에 꼭 필요합니다.
