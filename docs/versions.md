# 버전 모델과 확장판 (v1.0, v2.0)

모형 하나를 "버전"으로 묶어 둡니다. 버전 폴더 하나에 그 모형을 다시 만들고 채점하는 데 필요한 것이 모두 들어
있습니다: ontology(학습된 숫자를 담은 전이), 학습된 전이 파일, 혼합의 직접 예보 ontology, 지역 보정 가중치,
그리고 `manifest.json`(파일마다 sha256, 자료 격자와 기간, 2017년 점수, 만든 명령). ontology에는
`tc:modelVersion`, `tc:trainingYears`, `tc:gridSpacingDeg` 같은 표시가 붙고, `dynamics.core_of`로 ontology 하나만으로
같은 모형을 다시 만듭니다.

    python scripts/make_version.py --version v1.0 --onto ... --core ... --test ... --local ... --grid-deg 5.625 --train-years 2012 2013 2014 2015

## v1.0: 지금의 최고 구성 (`versions/v1.0`)

| | |
|---|---|
| 자료 | ERA5 5.625도(32x64), 학습 2012~2015, 평가(dev) 2016, 시험 2017 |
| 전이 | 준지균 잠재와도 12층, gate를 통과한 네 개체(memory, orography, regions, waves), `runs/grow2/final` |
| 혼합 | 지속(P) + 직접 예보(D) + 전이(T), 규모별 가중치 |
| 지역 보정 | 주변 5x9, 초기일의 네 시각(00/06/12/18 UTC), 18 UTC에서 출발한 전이 |

2017년 점수 (지역 보정, 1/3/5/10일): Z500 117.1/443.8/634.3/759.2, T850 1.003/2.454/2.869/3.068,
U850 1.586/3.678/4.404/4.779, T2m 0.869/1.823/2.069/2.200, msl 1.559/4.818/5.949/6.626.
혼합만(지역 보정 전): Z500 210.3/498.9/658.7/757.8.

## v2.0: 1.5도, 32년 확장판 (`versions/v2.0`)

같은 구성을 1.5도 격자에서 32년(1980~2011)으로 학습합니다. 평가 2016, 시험 2017은 그대로입니다(예전
tendency-core의 32년 기록과 같은 기간). GPU 서버에서 돌리도록 만들었습니다.

    pip install -r requirements.txt torch
    bash versions/v2.0/run.sh            # 자료 받기부터 버전 기록까지. 끝난 단계는 건너뛰므로 멈춘 곳부터 다시 돌릴 수 있음

단계:

1. **자료**: WeatherBench2의 240x121(극 포함) 격자에서 극의 두 줄을 빼고 119x240으로 받습니다. 한 번 받아 일평균과
   네 시각을 함께 씁니다. 네 시각은 지역 보정만 읽으므로 기본으로 2004~2011년(그리고 2016, 2017)만 둡니다.
2. **시작점**: v1.0 ontology를 1.5도 격자에서 컴파일합니다. 학습된 숫자는 물리 단위(km, 일, 조향 행렬, 하루에 몇
   도)라 그대로 옮겨지고, 격자에 묶인 두 숫자만 격자를 따릅니다: substep은 하루 12에서 48(같은 Courant 수),
   초확산은 2e16에서 1.0e14 m^4/s(가장 짧은 파의 감쇠 시간이 같음). ontology의 mesh와 Courant 수도 함께 바뀝니다.
3. **학습**: v1.0과 같은 손실(혼합이 설명하지 못하는 부분), 예보 1/2/3/5/7/10일, 배치 4, 600 iter.
4. **2017 채점**: 혼합 P+D+T, 규모별 가중치.
5. **지역 보정**: 32년치를 메모리에 올리지 않고 정규방정식을 배치마다 더해 같은 가중치를 냅니다(5.625도에서 메모리
   방식과 차이 3e-7). 주변 5x9의 이웃 간격은 4격자(6도)로, 5.625도의 5x9가 덮던 거리를 그대로 덮습니다.
   가중치를 `local_weights.npz`로 저장합니다.
6. **ontology 저장과 버전 기록**: 학습된 숫자를 1.5도 mesh의 ontology에 쓰고, ontology만으로 다시 만든 예보가
   학습된 모형과 같은지 확인한 뒤 `versions/v2.0/manifest.json`을 씁니다.

필요한 것: GPU(16 GB 이상), 메모리 32 GB 이상(1.5도 기후값만 2.7 GB), 디스크 약 200 GB(일평균 34년 91 GB, 네 시각
10년 107 GB; 네 시각을 32년 모두 두면 약 460 GB). 자료 받기는 이 서버 기준 1년에 약 8분입니다.

작은 점검(이 서버, CPU, 1.5도 30일치 x 3년):

    DATA=data/era5_1p5_smoke OUT=runs/v2_smoke DEVICE=cpu STEPS=1 FETCH_DAYS=30 TRAIN_YEARS=2015 SIX_YEARS=2015 \
      TRAIN_LEADS="1 2" DEV_DAYS=4 TEST_LIMIT=3 LOCAL_LEADS=1 VERSIONS=runs/v2_smoke/versions bash versions/v2.0/run.sh
