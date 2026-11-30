# PSO 기반 tendency-core ontology: 관계와 물리 구현 (2026-11-30)

기준 논문: H. Cheong, A. Butscher, "Physics-based simulation ontology: an ontology to support modelling and
reuse of data for physics-based simulation", *Journal of Engineering Design* 30 (2019) 655–687. 코드는
`ontocore/pso.py`, 제약은 `ontology/pso_shapes.ttl`, 검사는 `tests/test_pso.py`입니다.

## 왜 PSO인가

v000 ontology는 방정식·항·인자·연산자·물리량만 있는 평면 구조였습니다. 그 안에서는 "u"라는 기호와 "동서풍"이라는
실제 물리량이 구분되지 않고, ω가 연속방정식에서 나온다는 사실이나 R_d가 공기의 물성이라는 사실은 컴파일러
코드 안에만 있었습니다. PSO는 이것을 두 층으로 나눕니다.

- **PSO-Physics**: 현상 자체. 해석기(solver)와 무관하게 무엇이 존재하고 서로 어떻게 관계되는가 (BFO 범주).
- **PSO-Sim**: 해석기가 쓰는 정보. 영역, 격자, 시간 간격, 초기·경계 조건, 방정식. 모두 물리 층의 무언가에
  대한(**is about**) 정보 개체입니다.

tendency core에 그대로 대응시키면, 원시방정식의 기호·항·방정식은 PSO-Sim이고, 그 기호가 가리키는 대기·지구·
공기와 그 성질, 물리 법칙은 PSO-Physics입니다.

## 1. PSO-Physics: 현상

| PSO 범주 | 개체 | 관계 |
| --- | --- | --- |
| BFO: Process | `proc_atmospheric_flow` 전지구 대기의 흐름 | occupies temporal region → `interval_forecast` (1–10일), has participant → `agg_earth_atmosphere` |
| BFO: Object aggregate | `agg_earth_atmosphere` 지구와 대기 | |
| BFO: Object | `obj_atmosphere` 대기, `obj_earth` 자전하는 지구 | continuant part of → aggregate |
| PSO: Material substance | `sub_moist_air` 습윤 공기 | 대기 made of → 습윤 공기 |
| BFO: Fiat object part | `layer_1000/850/700/500` 기압면 층 | continuant part of → 대기 |
| PSO: Fiat object surface | `surf_ground` 지면 접촉층, `surf_top` 대기 상한, `surf_earth` 지표 | continuant part of → 대기 / 지구 |
| PSO: Contact | `contact_ground` 대기–지표 접촉 | s-depends on → 두 표면 |
| PSO: Physical property | 바람 u·v, 기온 T, 비습 q, 지오퍼텐셜 Φ, ω, Tv, 발산, 와도, t2m, sp, tcwv, msl, 지구 자전 각속도 | s-depends on → 대기 (지표 변수는 `surf_ground`), 자전은 → 지구 |
| PSO: Material property | 기체상수 R_d = 287.05, 정압비열 c_p = 1004.6, 가온도 계수 0.608 | s-depends on → 습윤 공기, **tc:value**에 수치 |
| PSO: Shape / Field | 지구 반지름 6.371e6 m, 중력장 9.80665 | s-depends on → 지구 |
| PSO: Physical behaviour | 운동량 / 열역학 / 수분 / 질량·기압 거동 | process profile of → 흐름, **tc:followsLaw** → 법칙 |
| tc:Mechanism (확장) | 수평 이류, 연직 이류, 코리올리, 메트릭, 기압경도, 단열 가열, 수렴, 이완, 기억, 확산, 위상 이동, 경도 강제, 결합 | process profile of → 흐름, followsLaw → 법칙 |

**physically related to**(대칭·추이)를 법칙별 하위 관계로 나눴습니다. 각 하위 관계는 `tc:underLaw`로 법칙을 가리킵니다.

| 하위 관계 | 법칙 | 예 |
| --- | --- | --- |
| relatedByContinuity | 질량 보존 | ω ~ 발산 |
| relatedByKinematics | 바람장의 정의 | 발산, 와도 ~ u, v |
| relatedByIdealGas | 습윤 공기 상태방정식 | Tv ~ T, q |
| relatedByHydrostatics | 정역학 평형 | Φ ~ Tv, sp ~ Φ, msl ~ sp, t2m |
| relatedByMomentum | 회전 구면 위 뉴턴 2법칙 | u ~ v, Φ, 자전 |
| relatedByThermodynamics | 열역학 1법칙 | T ~ ω, t2m ~ T |
| relatedByMoisture | 수증기 보존 | tcwv ~ q |
| relatedByTransport | 흐름에 의한 수송 | T, q ~ u, v, ω |
| **relatedByEvidence** | 경험적 규칙 (제1원리 법칙 없음) | 학습이 찾아서 추가 |

## 2. PSO-Sim: 해석기 정보

| PSO 범주 | 개체 | is about |
| --- | --- | --- |
| Domain | `domain_atmosphere` | 대기 |
| Mesh | `mesh_latlon` 32×64, 12기압면 | 대기의 모양 |
| Time step | `timestep_day` 86400 s, 리드 1/3/5/10일 | 예보 구간 |
| Initial condition | `ic_reanalysis` ERA5 일평균 | 대기 |
| Boundary condition | `bc_top` 대기 상한에서 ω = 0 | 대기, 상한 표면, ω |
| 기호 (tc:Quantity) | u, T, Φ850, f, κ/p, ... | 물리량 (+ 층) / 지구 모양·자전 / 공기 물성 |
| 방정식 | du/dt, dT/dt, ... | 해당 물리량 + 거동 (운동량, 열역학, ...) |
| 항 | 원시방정식 항과 학습된 항 | **tc:represents** (is about의 하위 관계) → 메커니즘 |

기호끼리의 유도 관계는 **tc:derivedFrom**으로 적었습니다(ω ← u, v; Tv ← T, q; u850 ← u).

## 3. ontology와 물리 구현의 연결

논문 표 3–5의 마지막 열(해석기 데이터 항목, 예: NASTRAN `MAT1.E`)에 해당하는 것을 ontology에 직접 기록합니다.

- 모든 기호: `tc:implementedBy`(수치 루틴 이름)와 `tc:inputs`(입력: 다른 기호, ERA5 채널, 수치를 가진 물리 개체).
  예: `q_f implementedBy "coriolis_parameter" ; inputs "prop_rotation"`, `q_omega implementedBy
  "continuity_integral" ; inputs "q_u q_v"`, `q_T implementedBy "data_channel" ; inputs "channel:t" ;
  dataItem "temperature"`.
- 모든 연산자: 이산화 방법(중앙차분, 주기 경계, 극 근처 한쪽 차분 등).
- 컴파일러 `pso.PsoContext`는 이 기록만 읽어서 계산합니다. 상수도 물리 층의 `tc:value`에서 가져옵니다.
  그래서 Turtle 파일에서 지구 자전 각속도를 바꾸면 코리올리 항이 바뀝니다(테스트로 확인).
- 기존 컴파일러와 같은 값을 내는지 모든 기호와 전체 tendency에서 테스트합니다(상대오차 1e-6 이하).

## 4. 학습이 바꾸는 것

학습 루프(scripts/run_llm_core.py)는 여전히 항(구조)과 리드별 계수를 바꿉니다. PSO 층이 붙으면서 두 가지가 늘었습니다.

1. 새 항은 커밋될 때 어떤 메커니즘을 나타내는지 자동으로 `tc:represents`가 붙습니다(인자에서 규칙으로 판정,
   v000의 19개 항은 원래 종류와 모두 일치).
2. 채택된 항이 두 물리량을 잇는데 둘 사이에 알려진 법칙 관계가 없으면, 물리 층에 `relatedByEvidence`가 추가됩니다.
   예: t2m 방정식에 500 hPa 바람에 의한 이류 항이 들어오면 `prop_t2m relatedByEvidence prop_u`. 항이 철회되면
   관계도 사라집니다. 즉 **ERA5가 물리 층의 관계를 고칩니다.**

## 5. LLM이 읽는 것

`pso.llm_text(o)`: 물리 층(클래스·관계·법칙·개체·법칙별 관계) → 시뮬레이션 층(영역·격자·조건·기호와 is about)
→ 방정식과 채택된 항. 약 8,500 토큰(평면 ontology는 3,200)입니다. 항 조각에는 메커니즘이 붙습니다.

```
tc:eq_u tc:hasTerm [ a tc:Term ; tc:represents tc:mech_pressure_gradient ;
    tc:hasFactor [ tc:hasOperator tc:op_ddlam ; tc:ofQuantity tc:q_Phi ] ,
        [ tc:hasOperator tc:op_id ; tc:ofQuantity tc:q_inv_a_cosphi ] ] .
```

## 6. 검사 (`pso.check`, `ontology/pso_shapes.ttl`)

- 물성·모양·장은 정확히 하나의 소유자(s-depends on), 물성의 소유자는 물질, 접촉은 표면 두 개
- 거동·메커니즘은 어떤 과정의 profile이고 법칙을 정확히 하나 따름, 과정은 참여자와 시간 구간을 가짐
- 층·표면은 하나의 물체의 부분, 대기는 물질로 만들어짐
- 시뮬레이션 층의 모든 개체는 무언가에 대한 것, 모든 기호는 구현 하나와 입력, 모든 항은 메커니즘 하나
- 물리 개체와 정보 개체는 서로소 (기호 u를 물리량으로 선언하면 게이트가 거부)
- 열린 문제는 실패가 아니라 note로 보고: 지면(`surf_ground`)에 경계조건이 없음(지금은 지표 변수를 예단변수로
  다룸), 중력장을 쓰는 기호가 없음(정역학 관계는 아직 항이 아니라 관계로만 있음)

## 한계

- BFO·PSO 용어는 논문에 IRI가 공개돼 있지 않아 로컬 네임스페이스에 옮겨 적었습니다. BFO 클래스에는
  `rdfs:seeAlso`로 OBO IRI를 달았습니다.
- 메커니즘 판정은 인자 패턴 규칙입니다. 경험적 항(이완, 기억, 확산, 결합)은 `law_empirical`을 따른다고 적었습니다.
- 논문의 "situation"(경계조건 정의)은 논문처럼 단순화된 정의(is about 세 개)만 씁니다.
