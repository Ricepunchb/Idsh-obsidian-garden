---
title: "Finance Jarvis — 대기업 금융권 AI 직무 면접 완벽 대비 가이드 & 기술 포트폴리오"
tags:
  - FinTech
  - AI-Engineering
  - Quant-Trading
  - LLM-Guardrails
  - Local-SLM
  - FinOps-Cost-Control
  - Strategic-War-Room
  - Anti-Hype-Engine
  - 3-Sleeve-Quant
  - Smart-Money-Flow
  - KIS-OpenAPI
  - System-Architecture
  - Red-Team-Testing
  - Interview-Prep
aliases:
  - Finance Jarvis Portfolio
  - 금융권 AI 면접 바이블
created: 2026-09-19
updated: 2026-12-11
---

# 🏦 Finance Jarvis — 금융권 AI 직무 면접 바이블 & 기술 포트폴리오

> [!abstract] **One-Liner Pitch (면접관의 귀를 사로잡는 한 줄 정의)**
> **"한국투자증권(KIS)·메리츠 OpenAPI 위에 로컬 System-1 SLM(`laya-router`)·3-Tier LLM 라우팅, 거시·쇼크·선동 판독 「미래전략실(Strategic War Room)」, 국내 수급/레짐·미국 3-Sleeve 퀀트 엔진을 결합하되, 수익률보다 앞서 '돈이 걸린 시스템이 실패하거나 AI·여론이 환각·과열·비용 폭주를 일으킬 때 어떻게 안전하게 검증하고 멈출 것인가(Fail-Safe · Shadow Audit · Deterministic Guardrails)'를 5.2만 줄의 실전 코드, 297개 자동화·레드팀 테스트, 2.5개월+ 무중단 운영으로 증명한 멀티 계좌 AI 트레이딩·리서치 플랫폼"**

- **GitHub Repository**: [https://github.com/Ricepunchb/Finance_Jarvis](https://github.com/Ricepunchb/Finance_Jarvis)
- **실행 및 운영 가이드**: [README.md](../README.md)

---

## 📑 목차 (Table of Contents)

1. [[#1. Executive Summary & 1분 엘리베이터 피치]]
2. [[#2. KIS Developers 공식 레포(`koreainvestment`) vs Finance Jarvis 심층 아키텍처 비교]]
3. [[#3. 금융권 핵심 설계 철학: 5대 Fail-Safe 원칙]]
4. [[#4. 전체 시스템 아키텍처 & 모듈 맵 (51.8K LOC Codebase Deep Dive)]]
5. [[#5. 핵심 엔지니어링 구현 상세 (면접 단골 기술 주제 8선)]]
6. [[#6. 실전 운영 & 복기 기반 트러블슈팅 (STAR 기법 8대 실전 사례)]]
7. [[#7. 정량적 검증(297 Tests) · 국내/미국 3년 백테스팅 & Mode 3 최적화 · 실운영 텔레메트리]]
8. [[#8. 대기업 금융권 AI 직무 실전 꼬리질문(Follow-up Q&A) 완벽 방어집]]

---

## 1. Executive Summary & 1분 엘리베이터 피치

| 항목 | 상세 스펙 및 엔지니어링 지표 (2026-12-11 기준) |
| :--- | :--- |
| **역할 / 기여도** | **1인 전담 (100%)** — 금융 도메인 설계 · 비동기 주문/체결 코어 엔진 · 로컬 SLM + 3-Tier LLM FinOps 파이프라인 · 거시/쇼크/선동 판독 **미래전략실(Strategic War Room)** · 국내 수급/레짐 및 미국 3-Sleeve 퀀트 전략 · 백테스터 · 멀티 계좌 관제 UI(6개 페이지) · 2.5개월+ 실전 장중 무중단 운영 |
| **개발 기간** | 프로토타입 (2025.11~12) ➔ **프로덕션 아키텍처 전면 재설계 및 실전 운영·고도화 (2026.09.19 ~ 2026.12.11, 진행 중)** |
| **기술 스택** | • **Core / Backend**: Python 3.12, FastAPI, `asyncio`, `aiohttp`, `websockets`, SQLite (`aiosqlite` WAL 모드), Pydantic v2<br>• **Quant / Macro / Market**: `pandas`, `numpy`, `pandas-ta`, `yfinance`, KRX 호가단위(Tick)·영업일 캘린더, 순수 USD 3-Sleeve 백테스터, 4계절 거시 국면·선동 팩트체커(100% 결정론적 Python)<br>• **AI / LLM / FinOps**: Google Gemini API (`google-genai`, Structured Output `response_schema`), 로컬 System-1 SLM (`laya-router` / `torch` / `transformers`), 3-Tier 모델 라우팅, 주간 예산 서킷브레이커(`$1.50`), 결정론적 3중 가드레일, Shadow 반사실(Counterfactual) 검증 원장<br>• **Frontend / Ops**: Streamlit (Multi-page 6종 + KIS 해외 시그널 룸), Plotly, Telegram Bot API, `tmux`, `fcntl.flock`, `uv`, `pytest` |
| **외부 연동** | 한국투자증권(KIS) OpenAPI (국내 REST + AES-CBC 실시간 체결/시세/프로그램 WebSocket), 메리츠증권 OpenAPI (미국주식 순수 USD REST + WS), **공식 거시 API(관세청 10일 잠정치 · 한국은행 ECOS · 미국 연준 FRED · Finnhub · Open DART)**, 네이버 금융(뉴스·컨센서스·리서치 리포트), YouTube Atom RSS/자막 화이트리스트, Yahoo Finance, CNN Fear & Greed |
| **코드 규모** | Python **51,842줄 (161개 파일)** — 프로덕션 코드 42,419줄(122개 파일) + 테스트 코드 9,423줄(39개 파일) / **자동화 단위·통합·레드팀 테스트 297개 전원 통과** |
| **실전 운영 환경** | **5개 독립 데몬 상시 분리 운영**: 계좌 4종(`isa` 절세 적립식 · `real` KIS 실전 스윙 · `mock` KIS 모의투자 · `meritz` 메리츠 미국 실전) + 중앙 공유 인텔리전스·미래전략실 데몬(`intel-master`) |
| **실운영 누적 지표** | 2.5개월+ 무중단 가동 — **총 2,571 사이클 / 13,890건 전수 의사결정 감사 스냅샷 / 542건 실체결** · **LLM/SLM 8,422건 추론 중 83.0%(6,992건)를 로컬 SLM(`$0`, 평균 21.0ms)으로 오프로딩하여 주간 실운영 비용 `$0.81~$1.20` 유지** · **미래전략실 17회 브리핑 / 386건 쇼크 검증 / 628건 유튜브 팩트체크 / 1,614건 Shadow 가상 개입 검증 축적** |

> [!quote] **🗣️ 면접 도입부 1분 자기소개 / 프로젝트 피칭 스크립트**
> "안녕하십니까. 저는 실제 자금이 투입되는 4개 멀티 계좌 환경에서 한국투자증권·메리츠 OpenAPI와 하이브리드 AI 파이프라인, 그리고 거시·쇼크 판독 「미래전략실(Strategic War Room)」을 결합해 2.5개월 이상 무중단 운용 중인 **Finance Jarvis(약 5.2만 줄, 297개 테스트)**를 설계하고 직접 운영해 온 지원자입니다.
>
> 저는 이 프로젝트를 구축하며 **'AI의 예측력'보다 '돈이 걸린 시스템이 실패하거나 AI·시장 여론이 환각·선동·비용 폭주를 일으켰을 때 자산을 어떻게 지킬 것인가'**에 가장 집중했습니다.
> 첫째, 멱등성 키를 지원하지 않는 증권사 주문 API 환경에서 크래시 시 이중 주문을 막기 위해 **주문 의도 상태머신(Order Intent FSM)과 `kis_order_no` 1:1 대조, 체결 즉시 실잔고 더블 체크 파이프라인**을 구축했습니다.
> 둘째, **LLM을 신뢰 경계 밖에 배치**해 회전율 상한(20%)이나 DEFCON 공격 주식 총노출 상한을 넘는 제안은 결정론적 코드(`AIRebalanceGuard`)가 임의 보정 없이 전면 반려하도록 했으며, 중앙 `intel-master` 데몬과 **로컬 System-1 SLM(`laya-router`) 3-Tier 라우팅**으로 실운영 **8,422건 추론 중 83.0%를 비용 `$0`(평균 21.0ms)**로 처리해 주간 API 비용을 **`$1` 내외**로 통제했습니다.
> 셋째, 관세청·한국은행 ECOS·미국 FRED 공식 통계 우선 폴백 체인과 **선동 판독기(Tier 0 시장 Z-Score 교차 검증)**를 갖춘 **미래전략실(War Room)**을 구축하고, 새 매매 정책을 바로 실주문에 붙이지 않고 **Shadow 반사실 원장(1,614건 누적)과 3년 인과 IS/OOS 백테스트·레드팀 적대적 테스트**로 검증하는 프로덕션 배포 규율을 적용했습니다.
> 넷째, 실전과 백테스터가 단일 전략 코어(SSOT)를 1:1 공유하는 구조 위에서 국내장은 **수급(Whale/Flow) 선행 감지·시장 레짐 가드·국면 조건부 계단식 수익 보전 래칫**으로 고도화했고, 미국장은 **3-Sleeve(코어 65% + NAV-가드 인컴 30% + SGOV 쉴드)** 전략으로 **3년 순수 달러 백테스트 세전 `+126.14%`(Sharpe `1.72`, 배당세 15% 차감 후 IS/OOS 일관 초과성과)**를 검증했습니다.
> 금융 도메인의 엄격한 안정성 위에 실용적이고 검증 가능한 AI 파이프라인을 결합할 줄 아는 엔지니어로서 기여하고 싶습니다."

---

## 2. KIS Developers 공식 레포(`koreainvestment`) vs Finance Jarvis 심층 아키텍처 비교

> [!important] **면접 필승 포인트: 왜 한국투자증권 공식 레포를 그대로 쓰지 않고 자체 아키텍처를 구축했는가?**
> 대기업 금융권 면접관들은 지원자가 단순히 오픈소스 예제(`open-trading-api`)를 복사해 붙였는지, 아니면 **레퍼런스 코드의 구조적 한계를 파악하고 프로덕션(Production) 수준으로 재설계했는지**를 집요하게 물어봅니다. 아래 비교표는 면접에서 **압도적인 변별력**을 만들어 줍니다.

### 2.1 한국투자증권 공식 GitHub (`github.com/koreainvestment`) 레포지토리 구조 파악

한국투자증권(KIS Developers)은 크게 두 축의 공식 오픈소스를 운영하고 있습니다.
1. **`koreainvestment/open-trading-api`**:
   - **`examples_llm/` & `llms.txt`**: LLM 에이전트가 단일 API(현재가 조회, 현금 주문 등)를 독립된 함수 단위로 쉽게 탐색·호출하도록 쪼개놓은 예제 모음.
   - **`examples_user/`**: 상품별(국내주식, 해외주식 등) 통합 함수 모음 및 실행 스크립트.
   - **`kis_auth.py` & `kis_devlp.yaml`**: 로컬 YAML 파일 하나에 단일 계좌/앱키를 적어두고, 동기(`requests`) 방식으로 REST 토큰과 웹소켓 접속키를 발급받는 공통 인증 모듈.
   - **`strategy_builder/` & `backtester/`**: YAML 기반 10종 프리셋 전략 빌더 및 Docker 기반 QuantConnect Lean 백테스터 연동.
   - **`MCP/`**: Claude Desktop이나 Cursor 등 외부 AI 툴에서 대화형으로 KIS API를 직접 호출하는 Model Context Protocol 서버.
2. **`koreainvestment/kis-ai-extensions`**:
   - 코딩 에이전트(Claude Code, Cursor, Gemini 등)에 KIS API 활용 스킬(`skills/`), 명령어(`commands/`), 훅(`hooks/`)을 주입하는 플러그인.

### 2.2 구조적 공통점 (Similarities)

| 비교 영역 | `koreainvestment` 공식 레포 | `Finance Jarvis` (본 프로젝트) | 공통 지향점 |
| :--- | :--- | :--- | :--- |
| **전 주기 파이프라인** | `strategy_builder` ➔ `backtester` ➔ `examples_user` 실주문 | `signal_engine` / `us_market/strategy` / `war_room/policy` ➔ `core/backtest` ➔ `TradingEngine` 실주문 + `replay`/Shadow 복기 | 전략 설계·과거 검증·실전 집행을 하나의 생태계로 통합 |
| **핵심 KIS 프로토콜** | OAuth2 `tokenP`, 주문 `hashkey`, 웹소켓 `Approval` + AES-256-CBC 복호화 + `PINGPONG` 에코 | 동일한 KIS 표준 규격 준수 ([`core/kis_client.py`](../core/kis_client.py), [`core/websocket_client.py`](../core/websocket_client.py)) | KIS 게이트웨이 보안·실시간 체결통보 명세 100% 준수 |
| **AI + 퀀트 결합** | `llms.txt`, `MCP/`, `kis-ai-extensions`로 AI 에이전트 연동 | `google-genai` + 로컬 SLM(`laya-router`) + 미래전략실 팩트체커 기반 3-Tier 에이전트 내재화 | AI를 금융 데이터 해석 및 투자 의사결정 보조에 적극 활용 |

### 2.3 결정적 아키텍처 차이점 7가지 (Architectural Differences — 면접 핵심 답변)

> [!tip] **한 줄 요약: "Developer SDK & AI Tooling (공식 레포)" vs "Fault-Tolerant Production Trading & Macro Platform (Finance Jarvis)"**
> KIS 공식 레포는 **"외부 개발자와 LLM이 KIS API를 쉽게 호출하도록 돕는 백화점식 예제(Stateless SDK)"**이고, Finance Jarvis는 **"내 돈이 걸린 4개 복수 계좌가 24/7 무인으로 돌아갈 때 발생하는 네트워크 단절·중복 주문·레이트 리밋·LLM 환각·거시 쇼크·API 비용 폭주를 통제하는 상태 기반 프로덕션 플랫폼(Stateful Platform)"**입니다.

| 구분 | `koreainvestment` 공식 레포의 구조 및 한계 | `Finance Jarvis`의 엔지니어링 해결책 (차별점) | 관련 모듈 |
| :--- | :--- | :--- | :--- |
| **① 실행 모델 & 유량 제어 (Concurrency & Rate Limit)** | • `requests` 기반 **동기(Synchronous) 블로킹 호출** 위주<br>• 동시 호출 시 `EGW00201`(초당 제한 초과) 즉시 발생 | • `asyncio` + `aiohttp` 커넥션 풀링 기반 **완전 비동기 아키텍처**<br>• `asyncio.Lock`과 `time.monotonic()`으로 실전(0.35s)/모의(1.2s) 호출 간격을 중앙 통제하고, `EGW00201`/`EGW00215` 수신 시 **조회(GET)만 지수 백오프 재시도** (주문 POST `hashkey=None` 방어 포함) | [`core/kis_client.py`](../core/kis_client.py) |
| **② 주문 멱등성 & 크래시 복구 (Idempotency & Crash Recovery)** | • **Stateless 단발성 호출**: `order_cash()` 직후 타임아웃/크래시 시 체결 여부 추적 불가<br>• 재실행 시 **이중 주문(Double Ordering)** 위험 노출 | • **Stateful 주문 의도 상태머신(Order Intent FSM)**: 주문 전 SQLite `order_intents`에 선기록(`PENDING` ➔ `SUBMITTED`) 및 **주문 POST 자동 재시도 금지**<br>• 재기동 시 `kis_order_no` 1:1 매칭 ➔ 180초 퍼지 매칭 ➔ 모호 시 `UNKNOWN` 종목 잠금 (해외주문 기간 폴백 조회 포함) | [`core/reconciliation.py`](../core/reconciliation.py)<br>[`core/db.py`](../core/db.py) |
| **③ 멀티 계좌 격리 & 웹소켓 세션 충돌** | • 단일 `kis_devlp.yaml` 및 홈 디렉토리 단일 토큰 파일 기준<br>• 동일 HTS ID로 다중 계좌 WS 연결 시 **기존 세션 강제 종료 및 무한 재연결 충돌** | • **5-데몬 격리 아키텍처**: 계좌 4종(`isa`/`real`/`mock`/`meritz`) + 중앙 `intel-master` 데몬을 프로필별 독립 DB·`flock`·토큰 캐시로 분리 (`.env.war_room` 공용 API 키 보존)<br>• 주 계좌(`real`)만 실시간 체결+시세/프로그램 WS(`H0STCNI0`/`H0STCNT0`/`H0UPPGM0`)를 구독하고 보조 계좌(`isa`)는 REST 대조 모드로 분리해 **HTS ID 충돌 원천 해결** | [`core/profile_manager.py`](../core/profile_manager.py)<br>[`core/websocket_client.py`](../core/websocket_client.py) |
| **④ AI 신뢰 경계 & FinOps 비용 통제** | • **MCP / Tool Calling 구조**: 외부 LLM이 도구를 직접 호출해 조회·주문 수행<br>• 환각 티커·과잉 매매·API 비용 폭주에 대한 코드 레벨 통제 부재 | • **LLM Outside Trust Boundary + 3-Tier FinOps**: LLM은 주문 API를 절대 직접 호출할 수 없으며, `AIRebalanceGuard`(회전율 20%·변동 10%p·DEFCON 총주식 상한 초과 시 무수정 전면 반려)와 1주 매수가능성 검증을 통과해야 함<br>• 중앙 `intel-master` + 2단계 Event Node 중복 제거 + **로컬 `laya-router`로 83.0% 추론을 `$0` 오프로딩** + 주간 예산 서킷브레이커(`$1.50`) 내장 | [`core/ai_rebalance_guard.py`](../core/ai_rebalance_guard.py)<br>[`core/intel/`](../core/intel/)<br>[`core/llm/decision_provider.py`](../core/llm/decision_provider.py) |
| **⑤ 거시 매크로 · 쇼크 · 멀티 브로커 인텔리전스** | • KIS OpenAPI 시세·계좌·주문 TR에 국한<br>• 공식 거시통계, 글로벌 쇼크 검증, ETF 구성종목 상속, 멀티 브로커 부재 | • **이기종 멀티 소스 융합**: KIS(국내) + 메리츠(미국 순수 USD) + **관세청·한은 ECOS·미국 FRED·Finnhub·DART** + 네이버 + YouTube 화이트리스트 결합<br>• **미래전략실(4계절 국면 · 7대 쇼크 Z-Score 선동 판독 · 나비효과)**, **3계층 ETF 인텔리전스**, **5-Factor 글로벌 발굴**, **고래/수급 2계층 감지** 구현 | [`core/war_room/`](../core/war_room/)<br>[`core/news/etf_mapper.py`](../core/news/etf_mapper.py)<br>[`core/us_market/discovery.py`](../core/us_market/discovery.py) |
| **⑥ 백테스터↔실전 단일 진실 공급원 (SSOT) & 레드팀 검증** | • `backtester/`가 외부 Docker QuantConnect Lean이나 별도 YAML 스펙을 써서 실전 코드와 구현 괴리(Implementation Drift) 존재 | • **Clean Architecture 단방향 의존 & 1:1 함수 공유**: 국내 `exit_guard`(Profit-Lock Ratchet·본전 보호)·`signal_engine`(`compute_ceiling_weight`)·`flow_signals`·`market_regime`, 미국 `us_market/strategy.py`, 거시 `war_room/policy.py`를 실전과 백테스터가 그대로 import<br>• **297개 테스트**(SSRF·NaN/Inf 포이즈닝·SQLi·Fail-Open 적대적 레드팀 포함)로 정합성 보증 | [`core/us_market/strategy.py`](../core/us_market/strategy.py)<br>[`core/war_room/policy.py`](../core/war_room/policy.py)<br>[`core/backtest/`](../core/backtest/) |
| **⑦ 사후 감사 · 타임머신 복기 · Shadow 반사실 검증** | • API 응답을 콘솔 출력·DataFrame 반환 후 휘발<br>• 과거 판단 근거 추적 및 신규 정책의 무위험 사전 검증 수단 부재 | • **13,890건 전 사이클 의사결정 스냅샷(`decision_log.context_json`) 영구 보존** + **1,614건 미래전략실 Shadow 반사실 원장(`war_room_shadow_log`)** 및 7일/30일/90일 자동 채점 성적표 운영 | [`ui/replay.py`](../ui/replay.py)<br>[`core/war_room/scorecard.py`](../core/war_room/scorecard.py)<br>[`core/pnl.py`](../core/pnl.py) |

---

## 3. 금융권 핵심 설계 철학: 5대 Fail-Safe 원칙

개인 프로젝트 수준의 자동매매와 **대기업 금융권 수준의 시스템**을 가르는 기준은 *"정상 상황에서 얼마나 돈을 버는가"*가 아니라 **"비정상 상황(네트워크 단절, API 장애, 사이드카 급락장, LLM 환각/선동, 비용 폭주)에서 어떻게 손실을 통제하는가"**입니다. Finance Jarvis는 코드베이스 전체에 다음 5대 원칙을 강제했습니다.

```mermaid
flowchart LR
    subgraph Principles["🛡️ Finance Jarvis 5대 Fail-Safe 아키텍처 원칙"]
        direction TB
        P1["1️⃣ 손실 제한 절대 우선권<br/>(ExitGuard · Profit-Lock Ratchet & 급락 Fast-Path)"]
        P2["2️⃣ 추측 금지 & 명시적 정지<br/>(UNKNOWN Lock · Kill-Switch · SHADOW Test Guard)"]
        P3["3️⃣ 신뢰 경계 밖의 AI & 계층적 진실<br/>(Deterministic Guardrails · Tier 0 Anti-Hype · $1.50 Breaker)"]
        P4["4️⃣ 보조 의존성 장애 격리<br/>(Authoritative-First Fallback · 48h Staleness · 429 Fast-Fallback)"]
        P5["5️⃣ 100% 감사 & 무위험 단계 검증<br/>(13,890건 Snapshot · 1,614건 Shadow Audit · 297 Red-Team Tests)"]
    end
    P1 --> P2 --> P3 --> P4 --> P5
```

1. **손실 제한 동작의 절대 우선권 (Exit-First Priority)**
   - 손절(`-6%`), 변동성 비례 ATR 트레일링 + **국면 조건부 계단식 수익 보전 래칫(Profit-Lock Ratchet)** + **1차 분할익절 후 하락전환 본전 보호(`TRAILING_BREAKEVEN_EXIT`, `+0.3%`)**([`core/exit_guard.py`](../core/exit_guard.py)), 그리고 미국 인컴 ETF의 배당 포함 Total-Return 및 NAV 붕괴 가드(`Close < SMA20 × 0.96`)는 재주문 쿨다운, 일일 손실 한도, 웹소켓 staleness 게이트, 시그널 계산보다 **무조건 최우선으로 평가되고 게이트를 우회**합니다.
   - 나아가 실시간 웹소켓 1분 스트림([`core/market_stream.py`](../core/market_stream.py))이 1~3분 내 `-1.5%` 이상 급락(`PLUNGE`)을 감지하면 30분 사이클을 기다리지 않고 **`exit_guard`를 즉시 재평가(Fast-Path)**합니다.
2. **추측 금지와 명시적 정지 (`UNKNOWN` Lock · Manual Reset Kill-Switch · Test Isolation)**
   - KIS 체결 대조 시 주문번호(`kis_order_no`)가 없고 ±180초 창 내 유사 체결 후보가 2건 이상이면, 임의 추측 없이 `UNKNOWN` 상태로 전환해 해당 종목의 신규 주문을 잠급니다([`core/reconciliation.py`](../core/reconciliation.py)).
   - 60초 내 주문 거부 3회 또는 관심종목 35% 이상 동시 VI/거래정지 감지 시 **Kill-Switch**를 즉시 트립하며, **해제는 오직 사람이 UI에서 수동으로만** 수행합니다([`core/risk.py`](../core/risk.py)).
   - 실거래 전환은 `IS_MOCK=False`(또는 `SHADOW_MODE=False`) **AND** `I_UNDERSTAND_REAL_MONEY_RISK=True` 이중 잠금을 요구하며, [`tests/conftest.py`](../tests/conftest.py)의 `autouse` 픽스처가 모든 `pytest` 실행 시 `SHADOW_MODE=True`를 강제해 테스트 중 실주문 사고를 원천 차단합니다.
3. **신뢰 경계 밖의 AI · 계층적 진실(Tier 0 Authority) · 비용 서킷브레이커**
   - LLM(Gemini)은 결코 주문 함수나 DB 상태 변경 함수를 직접 호출할 수 없습니다.
   - 모든 리밸런싱 제안은 `Pydantic` 스키마 강제 ➔ `candidate_universe` 대조 ➔ KIS 실시간 가격·종목명·1주 매수가능성 검증 ➔ [`AIRebalanceGuard`](../core/ai_rebalance_guard.py)(총 회전율 20%, 개별 변동 10%p, 편입/제외 각 2종목, **미래전략실 DEFCON별 공격 주식 총노출 상한 85%/65%/50%**)를 통과해야 하며, **한도 초과 시 클램핑(임의 축소) 없이 제안 통째로 반려(Reject)**합니다.
   - 미래전략실에서는 **Tier 3(유튜브·여론)가 절대 Tier 0(공식 통계·시장 가격 Z-Score)를 덮어쓸 수 없는** 4계층 신뢰도 원칙을 강제하고, [`UsageTracker`](../core/intel/usage_tracker.py)가 주간 API 비용 한도(`$1.50`) 초과 시 `BudgetExceededError`로 유료 호출을 차단해 로컬/결정론적 모드로 자동 강하합니다.
4. **보조 의존성 장애 격리 (Graceful Degradation & Authoritative-First Fallback)**
   - 관세청·한은 ECOS·FRED·Finnhub·네이버·YouTube·Gemini·로컬 SLM·KIS 수급 API 중 어느 하나가 장애를 일으켜도 트레이딩 루프를 죽이지 않습니다.
   - 미래전략실 수집기는 `TransientAPIError`(지수 백오프+지터) vs `PermanentAPIError`(Fast-Fail)를 구분해 **공식 통계 ➔ 시장 프록시(`yfinance`)로 무중단 폴백**하며([`core/war_room/collectors/resilient.py`](../core/war_room/collectors/resilient.py)), 미래전략실 브리핑이 **48시간 이상 미갱신(Stale)**이거나 DB 오류 발생 시 **중립(Fail-Open) 정책으로 자동 복귀**합니다.
   - Gemini API에서 `402` 크레딧 소진 또는 `429` 월간 지출 한도 초과(Monthly Spending Cap) 감지 시 백오프 대기 없이 **즉시 Fallback 모델로 Fast-Fallback**합니다.
5. **완전한 감사 가능성과 무위험 단계 검증 (Auditability & Shadow Counterfactual Validation)**
   - 매 사이클 종목별로 매수·매도는 물론 `NO_OP`(관망) 판단까지 원시 지표 일체를 `decision_log.context_json`에 영구 보존합니다(실운영 누적 **13,890건**).
   - 신규 거시 개입 정책(Mode 2/3)은 실주문에 바로 투입하지 않고 **`shadow` 모드**로 먼저 가동해 실주문은 건드리지 않은 채 가상 개입만 `war_room_shadow_log`(**1,614건 누적**)에 기록하고, **7일 뒤 실제 선행 수익률로 가치 기여도(`VALUE_ADD`)를 자동 채점**합니다.

---

## 4. 전체 시스템 아키텍처 & 모듈 맵 (51.8K LOC Codebase Deep Dive)

### 4.1 High-Level System Architecture (5-Daemon Production Topology)

```mermaid
flowchart TB
    subgraph Presentation["🖥️ Presentation Layer (Streamlit Multi-Page 6종 + KIS 해외 룸)"]
        Master["🏢 pages/0_계좌_마스터.py (:8500)<br/>4개 계좌 + intel-master 통합 관제 (동적 URL)"]
        Replay["📈 dashboard.py & ui/replay.py<br/>복기 · TWR 손익 · 매매달력 · 배당 (KRW/USD 자동포맷)"]
        AutoTrade["🤖 pages/1_KIS_자동매매.py<br/>엔진 제어 · 목표비중 · AI 리밸런싱 승인"]
        InsightUI["💡 pages/2_인사이트.py<br/>일 4회 AI 마켓 다이제스트 & 리포트"]
        BacktestUI["🧪 pages/5_전략_백테스트.py<br/>국내 스윙 · 미국 3-Sleeve 독립 백테스트 랩"]
        WarRoomUI["🛰️ pages/4_미래전략실.py<br/>DEFCON · 4계절 나침반 · 7대 쇼크 · 유튜브 팩트체크 · Shadow 감사"]
    end

    subgraph IntelLayer["🧠 Shared Intelligence & Strategic War Room Daemon (1 Process: intel-master)"]
        IntelDaemon["core/intel/daemon.py<br/>전 프로필 종목 합집합 수집 (30m) + War Room (1h/6h)<br/>EventDeduper (Exact Alias + 48h Event Node 병합)"]
        WarRoom["🛰️ Strategic War Room (core/war_room/)<br/>• Resilient Collectors (관세청 ➔ ECOS ➔ FRED ➔ yfinance)<br/>• regime_engine (4계절 국면 · DEFCON 1~5, $0)<br/>• fact_checker (7대 쇼크 Z-Score & 유튜브 선동 판독)<br/>• policy.py (SSOT: Advisory/Shadow/Mode 2/Mode 3)"]
        Router["3-Tier AI Routing & UsageTracker<br/>• Tier 1: 로컬 laya-router ($0, ~21ms, 83.0%)<br/>• Tier 2: Gemini 3.5 Flash Lite (요약/리포트)<br/>• Tier 3: Gemini 4 Smart (리밸런싱 · 브리핑)<br/>• 서킷브레이커: 주간 $1.50 상한"]
        IntelDB[("SQLite WAL<br/>data/jarvis_intel.db<br/>event_nodes · usage_ledger<br/>war_room_* · shadow_log")]
        IntelDaemon <--> WarRoom
        IntelDaemon <--> Router
        WarRoom <--> Router
        IntelDaemon <--> IntelDB
        WarRoom <--> IntelDB
    end

    subgraph ControlPlane["⚙️ Account Control Planes (4 Isolated Profiles: isa/real/mock/meritz, :8800~:8803)"]
        API["api/main.py<br/>프로필별 FastAPI & 스케줄러 호스트"]
        KREngine["🇰🇷 국내장 TradingEngine (core/engine.py)<br/>1. ExitGuard (손절 / Profit-Lock 래칫 / 본전보호 + WS 급락 Fast-Path)<br/>2. MarketRegimeGuard · Bad-News Veto · WarRoom Policy(Shadow/Mode 3)<br/>3. SignalEngine (일봉25%+30분봉45%+수급15%+밸류15%)<br/>4. Order Intent FSM & 실잔고 더블 체크"]
        USEngine["🇺🇸 미국장 3-Sleeve Engine (core/us_market/)<br/>• strategy.py (SSOT: Core 65% + TR/NAV-가드 인컴 30% + SGOV 5~35%)<br/>• rebalance.py (순수 USD 현금유입 · 거래소 자동해석 · EXCESS_LOSS_LOCKED)<br/>• discovery.py (5-Factor 100점 글로벌 종목 발굴)"]
        Agent["core/portfolio_agent.py & ai_rebalance_guard.py<br/>자본 인지형 1주 매수가능성 + DEFCON 상한 + 결정론적 반려 가드"]
    end

    subgraph Infra["🗄️ Storage & External Gateways"]
        ProfDB[("프로필별 독립 SQLite WAL<br/>jarvis_{isa,real,mock,meritz}.db<br/>+ engine_{profile}.lock (flock)")]
        Brokers["증권사 게이트웨이<br/>• KIS OpenAPI (REST + AES-CBC 체결/시세/프로그램 WS)<br/>• Meritz OpenAPI (순수 USD 해외주식 REST + WS)"]
        ExtData["외부 공식·시장 데이터 & 알림<br/>관세청 · 한은 ECOS · FRED · Finnhub · DART<br/>네이버 금융 · YouTube RSS · yfinance · CNN F&G · Telegram"]
    end

    Presentation <-->|REST / Read-Only SQLite| ControlPlane
    Presentation -->|Read-Only| IntelDB
    API --> KREngine
    API --> USEngine
    API --> Agent
    KREngine -->|Read-Only 공유 인텔 & 정책| IntelDB
    USEngine -->|Read-Only 공유 인텔 & 정책| IntelDB
    Agent -->|Read-Only 거시 컨텍스트| IntelDB
    Agent <--> Router
    KREngine <--> ProfDB
    USEngine <--> ProfDB
    KREngine <--> Brokers
    USEngine <--> Brokers
    IntelDaemon <--> ExtData
    WarRoom <--> ExtData
    USEngine --> ExtData
```

### 4.2 디렉토리 및 핵심 파일 1:1 매핑표 (`총 51,842 Lines / 161 Files`)

> [!note] **아키텍처 핵심 원칙: Clean Architecture & Pure Domain Functions (SSOT)**
> 순수 금융 판단 로직(I/O 없는 Pure Functions)과 외부 I/O 어댑터(KIS, Meritz, 관세청/ECOS/FRED, SQLite, Gemini)를 엄격히 분리했습니다. 미국장 전략 코어([`core/us_market/strategy.py`](../core/us_market/strategy.py)), 국내장 청산·밴드·수급·레짐 코어([`core/exit_guard.py`](../core/exit_guard.py), [`core/signal_engine.py`](../core/signal_engine.py), [`core/flow_signals.py`](../core/flow_signals.py)), 그리고 미래전략실 매매 정책 코어([`core/war_room/policy.py`](../core/war_room/policy.py))는 **실전 엔진과 백테스터가 단방향으로 1:1 공유(Single Source of Truth)**하여 구현 괴리(Implementation Drift)를 원천 제거했습니다.

| 레이어 | 파일 경로 | 핵심 역할 및 면접 어필 포인트 |
| :--- | :--- | :--- |
| **코어 오케스트레이터** | [`core/engine.py`](../core/engine.py) | 국내·해외 30분 주기 메인 루프. 시작 전 `reconciliation` 강제, WS 급락 Fast-Path, War Room 정책(Shadow/Mode 3) 연동, 종목별 예외 격리, 주문 의도 FSM 기록, 실잔고 더블 체크 |
| **미래전략실 (Strategic War Room)** | [`core/war_room/policy.py`](../core/war_room/policy.py) | **Mode 2/3 & Shadow 통합 정책 결정기(SSOT)**: `advisory`/`shadow`/`context`/`guarded` 4단계 라우팅, 48h staleness 중립 폴백, NaN/Inf 방어, DEFCON 총노출 상한, 쇼크/이벤트 Veto |
| | [`core/war_room/regime_engine.py`](../core/war_room/regime_engine.py) | **4계절 거시 국면 정량 판정기(LLM `$0`)**: 성장·물가·유동성·신용 스트레스를 선행/동행/후행 축으로 계산해 현재·예상 국면 및 출처 계보(`data_lineage`) 산출 |
| | [`core/war_room/fact_checker.py`](../core/war_room/fact_checker.py) | **출처 신뢰도 4계층 & 선동 판독기**: 글로벌 7대 쇼크와 유튜브 주장을 Tier 0 연관 자산 위험 방향 스트레스 Z-Score로 교차 검증(`STRUCTURAL_SHOCK` vs `RHETORIC_NOISE` vs `FALSE_PANIC`) |
| | [`core/war_room/collectors/resilient.py`](../core/war_room/collectors/resilient.py)<br>[`core/war_room/collectors/kr_macro.py`](../core/war_room/collectors/kr_macro.py)<br>[`core/war_room/collectors/market_macro.py`](../core/war_room/collectors/market_macro.py) | **Authoritative-First 폴백 체인**: `TransientAPIError`(지수 백오프+지터) vs `PermanentAPIError`(Fast-Fail). 관세청 10일 수출 ➔ 한은 ECOS ➔ FRED ➔ `yfinance` 무중단 폴백 |
| | [`core/war_room/collectors/youtube_monitor.py`](../core/war_room/collectors/youtube_monitor.py)<br>[`core/war_room/strategist.py`](../core/war_room/strategist.py)<br>[`core/war_room/scorecard.py`](../core/war_room/scorecard.py) | 유튜브 화이트리스트 Atom RSS/자막 수집(SSRF 도메인 화이트리스트 방어), 2·3차 나비효과 연쇄 파급 브리핑(예산 초과 시 규칙 기반 폴백), 30/90일 예측 & 7일 Shadow 자동 채점 성적표 |
| | [`core/war_room/api_keys.py`](../core/war_room/api_keys.py) | 프로필 전환 시에도 유실되지 않는 공용 `.env.war_room` 키 해석기 및 대시보드 연동 상태 진단 |
| **국내 수급 · 레짐 · 청산 · 스트림** | [`core/exit_guard.py`](../core/exit_guard.py) | 국내 손절(`-6%`) · **국면 조건부 계단식 수익 보전 래칫(Profit-Lock Ratchet)** · **1차 분할익절 후 하락전환 본전 보호(`TRAILING_BREAKEVEN_EXIT`)** · 미국 코어 전용 완화 트레일링(5.5×ATR/15% 분할) 완전 파라미터 격리 |
| | [`core/signal_engine.py`](../core/signal_engine.py) | 일봉(25%)·30분봉(45%)·수급(15%)·밸류(15%) 결합, `compute_ceiling_weight`(상승추세 2배 버퍼 + 목표 1.8배 상대 상한), 수급 역행 차단, **비대칭 악재 Veto**, TWAP 온보딩, ISA 적립식 모드 |
| | [`core/flow_signals.py`](../core/flow_signals.py) / [`core/market_stream.py`](../core/market_stream.py) / [`core/market_regime.py`](../core/market_regime.py) | 고래/수급 2계층(Layer A 순수 함수 + Layer B KIS 실수급), 실시간 WS 1분 롤링 집계(`SURGE`/`PLUNGE` 3분 디바운싱), 시장 전체 `RISK_OFF` 가드(방어자산 예외) |
| **미국장 3-Sleeve · 발굴 · 리밸런싱** | [`core/us_market/strategy.py`](../core/us_market/strategy.py) | **미국장 SSOT**: Core 65% + 배당 포함 TR/NAV-가드 인컴 30%(`Close >= SMA20`, 10일 쿨다운) + SGOV 쉴드(5~35%, `breadth <= 0.30` 및 War Room 선제 대피) |
| | [`core/us_market/rebalance.py`](../core/us_market/rebalance.py)<br>[`core/us_market/discovery.py`](../core/us_market/discovery.py)<br>[`core/us_market/notifier.py`](../core/us_market/notifier.py) | 순수 USD 현금유입형 리밸런싱, 메리츠 거래소(`NASD`/`NYSE`/`AMEX`) 자동 해석·영속화, `EXCESS_LOSS_LOCKED`, `0% STANDBY` 지원, 5-Factor 100점 발굴, 텔레그램 4대 핵심 트리거 정제 |
| **공유 인텔 · AI FinOps · 3-Tier 라우팅** | [`core/intel/daemon.py`](../core/intel/daemon.py)<br>[`core/intel/event_deduper.py`](../core/intel/event_deduper.py)<br>[`core/intel/usage_tracker.py`](../core/intel/usage_tracker.py) | **중앙 `intel-master` 데몬**: 전 계좌 합집합 30m 수집 + War Room 1h/6h 스케줄링, 2단계 Event Node 중복 제거(저점수 포함 영속화), `llm_usage_ledger` & 주간 `$1.50` 예산 서킷브레이커 |
| | [`core/llm/decision_provider.py`](../core/llm/decision_provider.py)<br>[`core/llm/gemini_provider.py`](../core/llm/gemini_provider.py) | **로컬 System-1 SLM(`laya-router`)** + `ShadowDecisionRouter`, `google-genai` 3-Tier 래퍼, `402`/`429 Monthly Spending Cap` 즉시 Fast-Fallback, 장애 시 `SAFE_HOLD` |
| **주문 복구 · 리스크 · 멀티 브로커** | [`core/reconciliation.py`](../core/reconciliation.py) / [`core/risk.py`](../core/risk.py) | 비멱등성 주문 복구 FSM(`kis_order_no` ➔ 180s 퍼지 ➔ `UNKNOWN` 잠금), 해외 기간 폴백, Kill-Switch(수동 해제), VI 35% 서킷브레이커 |
| | [`core/kis_client.py`](../core/kis_client.py) / [`core/meritz_client.py`](../core/meritz_client.py) | 비동기 HTTP 풀링, `asyncio.Lock` 유량 제어, `hashkey=None` 방어, 메리츠 `mac_address`·HTTP 500 JSON `rsp_cd` 어댑터 |
| **AI 에이전트 · ETF 지능** | [`core/portfolio_agent.py`](../core/portfolio_agent.py) / [`core/ai_rebalance_guard.py`](../core/ai_rebalance_guard.py) / [`core/news/etf_mapper.py`](../core/news/etf_mapper.py) | 자본 인지형 1주 매수가능성 + War Room 거시 컨텍스트·DEFCON 총주식 상한 + 결정론적 전면 반려 가드, 3계층 ETF 인텔리전스(`SINGLE_STOCK`/`THEMATIC`/`BROAD_INDEX`) 자기학습 영구 캐시 |
| **백테스팅 · 최적화 · 멀티 관제 UI** | [`core/backtest/engine.py`](../core/backtest/engine.py) / [`core/backtest/us_strategy.py`](../core/backtest/us_strategy.py) / [`scripts/optimize_war_room_mode3.py`](../scripts/optimize_war_room_mode3.py) | 국내 스윙(거래세 0.18%·수수료·슬리피지) 및 미국 3-Sleeve(순수 USD·배당세 15%·인과 상장) 백테스터, 3년 인과(`shift(1)`) IS/OOS Mode 3 그리드 최적화 하네스 |
| | [`core/pnl.py`](../core/pnl.py) / [`core/profile_manager.py`](../core/profile_manager.py) / [`ui/url_utils.py`](../ui/url_utils.py) / [`pages/4_미래전략실.py`](../pages/4_미래전략실.py) / [`pages/5_전략_백테스트.py`](../pages/5_전략_백테스트.py) | 입출금 보정 TWR·Total Return, 5-데몬 `tmux` 관제, 프로필별 KRW/USD 자동 포맷팅, MagicDNS/리버스 프록시 동적 대시보드 URL 생성, 미래전략실·전략 백테스트 독립 페이지 |

---

## 5. 핵심 엔지니어링 구현 상세 (면접 단골 기술 주제 8선)

### 5.1 비멱등성 증권사 API를 위한 주문 의도 상태머신(Order Intent FSM)과 2단계 체결 대조

> [!warning] **엔지니어링 문제 정의**
> Stripe 등 현대적 결제 API와 달리, 증권사 주문 REST API(KIS·메리츠)는 클라이언트가 지정하는 **멱등성 키(Idempotency Key)를 지원하지 않습니다.** 주문 요청 직후 타임아웃이나 프로세스 강제 종료가 발생하면 원장 반영 여부를 알 수 없어, 단순 재시도 시 **치명적인 이중 주문(Double Execution)**이 발생합니다.

```mermaid
stateDiagram-v2
    [*] --> PENDING: 1. 주문 전송 직전 SQLite 선기록 (Write-Ahead)
    PENDING --> NOT_SUBMITTED: 브로커 응답 전 로컬 예외 (명백한 미전송)
    PENDING --> SUBMITTED: 주문 API 호출 (kis_order_no / odno 기록, POST 재시도 금지)
    PENDING --> REJECTED: 브로커 즉시 거부 응답 (rt_cd != 0)

    state "재기동 시 Startup Reconciliation (core/reconciliation.py)" as Recon {
        SUBMITTED --> MatchCheck: 당일 체결내역 조회 (해외는 기간 폴백 조회 포함)
        MatchCheck --> FILLED: ① 주문번호 1:1 일치 OR ② ±180초 내 단일 후보(1건) 체결 완료
        MatchCheck --> PARTIALLY_FILLED: 일부 수량 체결 (ccld_qty > 0)
        MatchCheck --> CANCELLED: 원장 취소 확인 (cncl_yn == 'Y')
        MatchCheck --> NOT_SUBMITTED: 후보 0건 (브로커 미도달 확정)
        MatchCheck --> UNKNOWN: ⚠️ 퍼지 매칭 후보 2건 이상 (추측 금지 -> 해당 종목 주문 Lock!)
    }

    FILLED --> [*]: positions 테이블 실잔고 더블 체크 동기화
```

- **구현 핵심 ([`core/reconciliation.py`](../core/reconciliation.py), [`core/engine.py`](../core/engine.py))**:
  1. **Write-Ahead Intent & POST 무재시도 원칙**: 네트워크 전송 전 SQLite `order_intents`에 `PENDING` 레코드를 선커밋합니다. `GET` 조회만 지수 백오프 재시도를 허용하고, **`POST` 주문은 타임아웃이 나도 절대 자동 재시도하지 않습니다.**
  2. **2단계 하이브리드 매칭 + 해외 기간 폴백**: 1순위는 채번 주문번호(`kis_order_no`, 선행 `'0'` 정규화) 1:1 매칭, 2순위는 응답 수신 전 크래시 케이스에 한해 `종목 + 매매구분 + 수량 + 지정가 + ±180초` 퍼지 매칭을 수행합니다. 미국장 자정 경계(KST 날짜 전환)에서 당일 체결 조회가 누락되는 문제는 메리츠 `/trading/v1/overseas/orders/history` 기간 폴백 조회로 해결했습니다.
  3. **이중 실잔고 동기화 (Double-Check Ground Truth)**: WS 체결 콜백 수신 즉시 1차, 매 30분 사이클 말미에 REST 실잔고 조회(`reconcile_positions`)로 2차 동기화하여 HTS/MTS 수동 매매와 유령 잔고까지 보정합니다.

---

### 5.2 국내장 전략 고도화: 수급(Whale/Flow)·레짐·WS 1분 스트림 & 국면 조건부 수익 보전 래칫(Profit-Lock Ratchet)

> [!tip] **퀀트 진화 스토리: "어떻게 진입 타이밍과 청산·수익 보전을 실전↔백테스트 100% 정합하게 만들었는가?"**
> 실전 2.5개월 복기에서 ① 뉴스 감성의 후행성, ② 사이드카 폭락일 역추세 손절, ③ 고변동(고ATR) 종목의 트레일링 미무장 및 1차 분할익절 후 하락전환 시 수익 반납(-6% 손절 추락), ④ AI 목표비중 대폭 하향 시 과대비중 방치 문제를 차례로 식별해 5가지 결정론적 모듈로 해결했습니다.

- **2계층 고래/수급 감지 ([`core/flow_signals.py`](../core/flow_signals.py))**:
  - **Layer A (가격·거래량 수급 프록시, 순수 함수 — 백테스트 100% 공유)**: 상대거래량(`RVOL >= 1.8` 방향성 스파이크) + 롤링 `VWAP` 괴리 + `CMF(20)` + `OBV` 기울기를 결합해 스마트머니 매집/분산을 수치화합니다.
  - **Layer B (KIS 국내 실수급)**: 종목별 프로그램매매 순매수, 외인/기관 순매수, 체결강도, 실시간 WS 1분 스냅샷을 결합하며 장애 시 Layer A로 자동 폴백합니다.
- **시그널 결합 개편 · 비대칭 악재 Veto · 상대 과비중 상한 ([`core/signal_engine.py`](../core/signal_engine.py))**:
  - 방향성 가중합을 **일봉(25%) + 30분봉(45%) + 수급(15%) + 밸류에이션(15%)**으로 구성하고, 수급이 강한 `SELL(>= 0.60)`이면 매수를 억제(`flow_divergence_veto`), 뉴스 감성은 **극단적 악재(`SELL & strength >= 0.70`)일 때만 신규 매수를 차단하는 비대칭 Veto(`is_bad_news_veto`)**로 분리했습니다.
  - **`compute_ceiling_weight` (실전·백테스트 1:1 공유)**: 상승추세 종목은 주도주 소익절 방지를 위해 강제 축소 버퍼를 2배 허용하되, AI 리밸런싱이 목표비중을 대폭 하향했을 때 과도한 괴리를 막기 위해 **상대 상한(`min(raw_ceiling, max(target × 1.8, target + band + 4%p))`)**을 함께 적용합니다.
- **국면 조건부 계단식 수익 보전 래칫 & 20SMA 추세 청산 정합 ([`core/exit_guard.py`](../core/exit_guard.py), [`core/indicators.py`](../core/indicators.py))**:
  - **무장 상한 캡**: 고ATR 종목이 트레일링 무장에 실패하는 문제를 막기 위해 무장 기준에 상한(`비추세 +6.5%` / `상승추세 +12%`)을 부여하고, `is_uptrend` 정의를 `SMA20 >= SMA60 AND Close >= SMA20`으로 실전과 백테스트에 1:1 정렬했습니다.
  - **Profit-Lock Ratchet (비추세/20일선 이탈 시)**: 고점이 `+6.5%` 이상 도달하면 고점 수익의 `30%`, `+10%` 도달 시 `45%`, `+15%` 도달 시 `60%`를 최소 바닥 보전선(`floor_pct`)으로 자동 잠궈 번 수익이 손실로 돌아서는 것을 방어합니다.
  - **1차 분할익절 후 잔여물량 본전 보호 (`TRAILING_BREAKEVEN_EXIT`)**: `partial_tp_taken=True`를 DB에 영속화해, 상승추세 1차 분할 익절 이후 확정 하락추세(`SMA20 < SMA60 & Close < SMA20`)로 전환되어 본전선(`+0.3%`) 이하로 내려오면 `-6%` 손절까지 방치하지 않고 잔여 전량을 정리합니다.
- **실시간 WS 1분 스트림(`MinuteFlowAggregator`) & 시장 레짐 가드 ([`core/market_stream.py`](../core/market_stream.py), [`core/market_regime.py`](../core/market_regime.py))**:
  - KIS 실시간 체결(`H0STCNT0`)·프로그램(`H0UPPGM0`) 틱을 1분 롤링 집계해 `-1.5%` 급락(`PLUNGE`) 시 `exit_guard`를 3분 디바운싱으로 즉시 트리거하며, 벤치마크(`069500`/`SPY`) `-1.5%` 이하 급락 시 `RISK_OFF`로 신규 매수를 차단합니다(채권·금·`SGOV` 방어자산 예외).

---

### 5.3 미국장 3-Sleeve 퀀트 아키텍처 (User Core 65% + TR/NAV-가드 인컴 30% + SGOV 쉴드) & SSOT 설계

> [!tip] **도메인 엔지니어링 하이라이트: "왜 미국장을 Dual-Sortino Top-1에서 3-Sleeve로 진화시키고 실전 배당 Total-Return까지 동기화했는가?"**
> 초기 `Dual-Sortino Top-1`은 3년 세전 `+184.16%`로 수익률은 높았지만 **95회 전량 교체로 보유 평가손익률이 `+7.40%`에 불과**해 한국 거주자의 해외주식 양도소득세(22%)와 실전 슬리피지가 과도했습니다. 또한 고배당 커버드콜 ETF(`NVDY`, `TSLW` 등)는 **배당보다 원금 하락이 큰 NAV 잠식 함정**이 존재하며, 실전 일봉만 보면 배당락일 하락을 손절로 오인하는 치명적 함정이 있었습니다.

```mermaid
flowchart TB
    subgraph ThreeSleeve["🇺🇸 미국장 User Core 3-Sleeve 아키텍처 (core/us_market/strategy.py — SSOT)"]
        direction LR
        Core["🏛️ Core Sleeve (65%)<br/>사용자 핵심 성장·배당 앵커 복리<br/>• 트레일링: 5.5×ATR 무장(≥+25%) / 4.5×ATR 폭<br/>• 상승추세 시 15%만 부분 익절 (경계 시 20%)<br/>• 과비중 트림 상한: +12%p (+1% 수익 가드)"]
        Income["💵 Income Sleeve (30%, Top-2 × 15%)<br/>고배당 커버드콜 ETF 20거래일 로테이션<br/>• 선정: Total-Return(Adj Close) Dual-Sortino 상위 2종<br/>• 필수 진입 필터: Raw Close ≥ SMA20 (NAV 잠식 차단)<br/>• 방어 청산: Close < SMA20×0.96 OR 배당포함 TR -6% (10일 쿨다운)"]
        Shield["🛡️ SGOV Cash Shield (5% ~ 35%)<br/>초단기 미국채 안전판<br/>• 강세장 바닥 비중: 최소 5% (30m 강제 트림 예외)<br/>• 인컴 미충족 슬롯 즉시 파킹<br/>• Risk-Off (breadth ≤ 0.30) 또는 War Room VIX/HY 스트레스 시 선제 대피<br/>• 배당금/부분익절 유휴 달러 자동 파킹"]
    end
    Income -- "NAV 미달 슬롯 / Risk-Off · War Room 선제 대피" --> Shield
    Core -- "15~20% 부분익절 유휴 달러" --> Shield
```

- **Clean Architecture 단일 진실 공급원 (SSOT, [`core/us_market/strategy.py`](../core/us_market/strategy.py))**:
  - 백테스터([`core/backtest/us_strategy.py`](../core/backtest/us_strategy.py)), 실전 트레이딩 엔진([`core/engine.py`](../core/engine.py)), 리밸런서([`core/us_market/rebalance.py`](../core/us_market/rebalance.py)), 30분 시그널 스캐너([`core/us_market/signals.py`](../core/us_market/signals.py))가 **단일 도메인 코어와 `USThreeSleeveConfig`를 1:1 공유**합니다(국내장 `TRAILING_*` 파라미터와 완전 격리).
- **실전 배당락 Total-Return 병합 & NAV 잠식 이중 가드 (`evaluate_us_income_guard`)**:
  - 실전 메리츠 일봉에 배당 조정 종가(`adj_close`)·현금 배당(`dividends`)을 병합해 **`entry_opened_at` 시점부터의 실제 배당 포함 총수익(TR)**으로 손절(`-6%`)과 트레일링(`+6% 무장 / -5% 폭`)을 판정함으로써, 분배금 지급일(배당락) 주가 하락을 손절로 오인하는 실전 버그를 제거했습니다.
  - 동시에 **진입·보유는 실제 주가(`Raw Close >= SMA20`)**로 검증하고, 청산 시 **10일 인컴 쿨다운**을 30분 엔진과 리밸런서 양쪽에서 강제합니다.
- **세금 절감형 순수 USD 리밸런싱 · 거래소 자동 해석 · 5-Factor 발굴**:
  - 달러 추가 입금 시 기존 주식 매도 없이 부족 종목만 매수하는 **현금 유입형(Cash-Inflow) 리밸런싱**, 원화 자동환전 차단(`intg_marg_iqry_yn='N'`), 손실 포지션 바닥 매도 금지(`EXCESS_LOSS_LOCKED`), 미편입 대기종목 `0% STANDBY` 관리, 그리고 **메리츠 미국 거래소 코드(`NASD`/`NYSE`/`AMEX`) 불일치 자동 해결·DB 영속화**를 구현했습니다.
  - [`core/us_market/discovery.py`](../core/us_market/discovery.py)는 퀀트/모멘텀(25)·월가 컨센서스(25)·S&P 섹터 상대강도(20)·밸류에이션(15)·외신 서프라이즈(15) 5-Factor 100점 모델로 글로벌 후보군을 채점하며, [`core/us_market/notifier.py`](../core/us_market/notifier.py)는 텔레그램 알림을 4대 핵심 트리거+종목명 표기로 정제해 노이즈를 제거했습니다.

---

### 5.4 AI FinOps & 하이브리드 추론 파이프라인: `intel-master` · Event Node 중복 제거 · 로컬 System-1 SLM 3-Tier 라우팅

> [!important] **금융권 AI 엔지니어 직무 최강 차별화 무기: "LLM을 싸고 빠르고 안전하게 운영하는 FinOps 아키텍처"**
> 금융 현업에서 LLM을 도입할 때 가장 먼저 부딪히는 벽은 **① 멀티 계좌/멀티 프로세스의 중복 호출 비용**, **② 수십 개 언론사의 동일 사건 복제 기사 재분석**, **③ 클라우드 API 레이트 리밋/월간 한도 초과(`429`)**입니다. Finance Jarvis는 이를 4계층 FinOps 파이프라인으로 해결하고 **3주간 실전 프로덕션 DB(`data/jarvis_intel.db`, 8,422건)에서 수치로 입증**했습니다.

```mermaid
flowchart LR
    A["4개 계좌 DB 종목 합집합<br/>(KR + US Union)"] --> B["1️⃣ intel-master 단일 데몬<br/>(30m 뉴스 + 1h/6h War Room)<br/>중복 수집 4x ➔ 1x 절감"]
    B --> C["2️⃣ 2단계 EventDeduper<br/>• Exact Alias (cluster/URL)<br/>• 48h Event Node 병합<br/>(9,867 Alias ➔ 7,213 Node)"]
    C -- "신규 사건만 통과" --> D{"3️⃣ 3-Tier AI 라우터<br/>(ShadowDecisionRouter)"}
    D -- "Tier 1: 뉴스 Veto / 1차 서프라이즈<br/>(전체의 83.0%)" --> T1["⚡ 로컬 laya-router (SLM)<br/>KR: multilingual / US: en<br/>비용 $0.00 · 평균 21.0ms"]
    D -- "Tier 2: 고점수 3문장 요약 / 리포트" --> T2["☁️ Gemini 3.5 Flash Lite<br/>(429 시 3.6 Flash Fast-Fallback)"]
    D -- "Tier 3: 리밸런싱 · War Room 브리핑" --> T3["🧠 Gemini 4 Smart<br/>(핵심 고지능 추론 0.7% 집중)"]
    T1 & T2 & T3 --> E["4️⃣ UsageTracker 원장<br/>주간 예산 $1.50 서킷브레이커"]
```

1. **중앙 공유 인텔리전스 데몬 (`intel-master`, [`core/intel/daemon.py`](../core/intel/daemon.py))**: 4개 계좌의 중복 뉴스·거시 수집을 1-Producer / N-Consumer(Read-Only)로 통합해 API 호출을 1/4로 축소.
2. **2단계 사건 노드(Event Node) 중복 제거 ([`core/intel/event_deduper.py`](../core/intel/event_deduper.py))**: 1단계 Exact Alias(`cluster_id`/URL SHA-256) ➔ 2단계 48시간 동일종목 Event Node 병합(한영 어근/동의어·자카드 `>=0.35`·핵심 토픽·Overlap `>=0.70`). **75점 미만 저점수 뉴스도 노드로 영속화**해 30분 배치의 무한 재분석 누수를 원천 차단(`9,867` Aliases ➔ `7,213` Event Nodes 병합).
3. **로컬 System-1 SLM (`laya-router`) A/B 벤치마크 & Shadow-to-Active 승격 ([`core/llm/decision_provider.py`](../core/llm/decision_provider.py), [`scripts/benchmark_open_jev.py`](../scripts/benchmark_open_jev.py))**: RTX 3090에서 한국어 20건+영문 20건 골든셋으로 `Laya`/`Von`/`Clef`를 비교해 승자 `Laya`를 한글 감지 기반 `laya-router`로 래핑하고, `ShadowDecisionRouter` 병행 검증 후 실전 승격(예외 시 Tier 2 자동 폴백).
4. **주간 예산 서킷브레이커 & `429 Monthly Spending Cap` Fast-Fallback ([`core/intel/usage_tracker.py`](../core/intel/usage_tracker.py), [`core/llm/gemini_provider.py`](../core/llm/gemini_provider.py))**: 주간 `$1.50` 상한 초과 시 `BudgetExceededError`로 유료 호출을 차단하고 결정론적 매매·규칙 기반 브리핑으로 무중단 강하.

> [!success] **실전 프로덕션 DB(`data/jarvis_intel.db`) 3주간 실측 FinOps 성과 (W48~W50, `2026-11-24 ~ 2026-12-11`, 총 8,422건)**
> | 티어 / 모델 | 담당 태스크 | 실운영 호출 수 | 비중 | 평균 지연시간 | 실측 비용 (USD) |
> | :--- | :--- | :---: | :---: | :---: | :---: |
> | **Tier 1 · 로컬 `laya-router`** | `news_sentiment` (KR/US 악재 Veto) | **5,388건** | **64.0%** | **21.0 ms** | **`$0.0000`** |
> | **Tier 1 · 로컬 `laya-router`** | `us_surprise_filter` (미장 1차 필터) | **1,604건** | **19.0%** | **52.6 ms** | **`$0.0000`** |
> | **Tier 2 · `gemini-3.5-flash-lite`** | `us_surprise` · `insight_digest` · `report_batch` | 1,283건 | 15.2% | 965 ~ 4,467 ms | `$0.2833` |
> | **Tier 2 · `gemini-3.6-flash` (Fallback)** | `us_surprise` (`429` Fast-Fallback) | 84건 | 1.0% | 324.7 ms | `$0.0000` |
> | **Tier 3 · `gemini-4-hydrogen`** | `rebalance` (54건) · `war_room_briefing` (9건) | 63건 | 0.7% | 33.5 ~ 34.6 s | `$2.6873` |
> | **합계 (W48 `$0.96` / W49 `$1.20` / W50 `$0.81`)** | **로컬 SLM 오프로딩률 83.0% (6,992건)** | **8,422건** | **100%** | — | **`$2.9706` (3주 합계, 전 주 `$1.50` 이하)** |

---

### 5.5 미래전략실(Strategic War Room): Authoritative-First 거시 파이프라인 · 선동 판독기 · Mode 2/3 & Shadow 검증

> [!important] **신규 핵심 아키텍처 (2026.12): "어떻게 거시·지정학·유튜브 선동을 정량 검증하고, 실전 손실 위험 없이 매매 엔진에 통합했는가?"**
> 기존 개별 종목 지표만으로는 **관세·지정학 분쟁·엔캐리 청산·신용경색(HY OAS)** 같은 거시 충격에 선제 대응하기 어렵고, 반대로 자극적 속보나 유튜브 공포 선동에 휘둘리면 바닥 투매가 발생합니다. Finance Jarvis는 이를 해결하기 위해 **`intel-master` 내에 독립 거시 전략 부서(`core/war_room/`, 약 4,500줄)와 4단계 무위험 통합 정책(`policy.py`)**을 구축했습니다.

```mermaid
flowchart TB
    subgraph Collectors["1️⃣ Authoritative-First 복원력 수집 (resilient.py)"]
        KR["🇰🇷 한국 공식 1순위<br/>관세청 10일 수출 ➔ 한은 ECOS ➔ yfinance 폴백"]
        US["🇺🇸 미국 공식 1순위<br/>미국 연준 FRED ➔ Finnhub ➔ yfinance 폴백"]
        Events["🌍 7대 쇼크 & 유튜브 화이트리스트<br/>글로벌 뉴스 · DART · YouTube Atom RSS/자막<br/>(SSRF 도메인 화이트리스트 방어)"]
    end

    subgraph DeterministicCore["2️⃣ 100% 결정론적 거시·선동 판독 코어 (LLM 비용 $0)"]
        Regime["🧭 4계절 국면 엔진 (regime_engine.py)<br/>성장×물가×유동성×신용 (선행/동행/후행)<br/>➔ GOLDILOCKS/REFLATION/STAGFLATION/DEFLATION<br/>➔ DEFCON 1~5 & data_lineage 기록"]
        AntiHype["🔍 4계층 선동 판독기 (fact_checker.py)<br/>Tier 3 여론은 절대 Tier 0 가격 반응 덮어쓰기 금지!<br/>연관 자산 위험 방향 스트레스 Z-Score 교차 검증<br/>➔ STRUCTURAL_SHOCK vs RHETORIC_NOISE vs FALSE_PANIC"]
    end

    subgraph PolicyLayer["3️⃣ 단계적 통합 정책 (policy.py — SSOT & 48h Staleness 중립 폴백)"]
        M1["Mode 1 · advisory<br/>브리핑 · 2·3차 나비효과 자문 전용"]
        MS["🔬 shadow (현재 실운영 검증 중)<br/>실주문 미개입 · war_room_shadow_log(1,614건)<br/>➔ 7일 선행수익률 자동 채점"]
        M2["Mode 2 · context<br/>AI 리밸런싱 컨텍스트 · DEFCON 총주식 상한(85/65/50%)<br/>발굴 섹터 틸트 · WAR_ROOM_SHIFT 트리거"]
        M3["Mode 3 · guarded (3Y IS/OOS 최적화)<br/>선동 역발상 밸브 · 미장 인컴 선제 SGOV 대피<br/>쇼크 48h Veto · FOMC/CPI 12h 스탠드다운 · VIX≥35 동결"]
    end

    Collectors --> DeterministicCore
    Regime --> PolicyLayer
    AntiHype --> PolicyLayer
    M1 -.-> MS -.-> M2 -.-> M3
```

1. **Authoritative-First 폴백 체인과 출처 계보(`data_lineage`, [`core/war_room/collectors/resilient.py`](../core/war_room/collectors/resilient.py))**:
   - `TransientAPIError`(타임아웃·429·5xx)는 지수 백오프+지터로 최대 3회 재시도하고, `PermanentAPIError`(401/403 인증 실패·키 미설정·400)는 즉시 Fast-Fail하여 다음 우선순위 프로바이더로 넘깁니다.
   - 한국 수출은 `관세청 10일 잠정치 ➔ 한은 ECOS 월간 ➔ yfinance SOX/구리`, 미국 성장은 `FRED 공식 ➔ yfinance XLY/XLP` 순으로 채택하며, 어느 출처가 쓰였는지 `data_lineage`에 기록해 대시보드에 투명하게 노출합니다.
2. **출처 신뢰도 4계층 & 선동 판독기 ([`core/war_room/fact_checker.py`](../core/war_room/fact_checker.py))**:
   - 글로벌 **7대 쇼크 도메인**(`GEOPOLITICS`, `SANCTIONS_TRADE`, `POLITICS_POLICY`, `CYBER_OUTAGE`, `CORPORATE_SCANDAL`, `SYSTEMIC_CREDIT`, `FORCE_MAJEURE`) 각각에 검증용 Tier 0 시장 자산과 위험 방향(예: `SANCTIONS_TRADE` ➔ `SOX(-1)`, `USDKRW(+1)`, `DXY(+1)`, `COPPER(-1)`)을 매핑했습니다.
   - 정치인 관세 엄포나 유튜브 공포 선동이 쏟아져도 연관 자산의 위험 방향 스트레스 `Z-Score < 1.2`이면 **`RHETORIC_NOISE`(수사적 블러핑)** 또는 **`FALSE_PANIC`(가짜 패닉)**으로 자동 감점하고, 실제 시장 이상 반응(`Z >= 2.0`)이 동반될 때만 **`STRUCTURAL_SHOCK`**으로 격상합니다.
3. **Mode 2/3 & Shadow 반사실 검증 아키텍처 ([`core/war_room/policy.py`](../core/war_room/policy.py), [`core/war_room/scorecard.py`](../core/war_room/scorecard.py))**:
   - **Mode 2 (`context`)**: AI 리밸런싱 프롬프트에 거시 국면·나비효과를 주입하고, `AIRebalanceGuard`에서 DEFCON별 공격 주식 총량 상한(`DEFCON 3: 85% / DEFCON 2: 65% / DEFCON 1: 50%`)을 강제하며, 4계절 국면별 종목 발굴 섹터 틸트를 적용합니다.
   - **Mode 3 (`guarded`)**: 3년 인과(`shift(1)`) IS/OOS 백테스트 최적화로 확정된 4대 실시간 가드레일(① 과열/경계 시 국내 매수 문턱 `0.50 -> 0.62`·크기 `0.5x`·상승추세 분할익절 `0.40 -> 0.70` 및 가짜 패닉 시 ISA 적립 `1.4x` 가속, ② VIX≥28 / HY OAS≥4.5%p / HYG-IEF Z≤-2.2 시 미국장 3-Sleeve 인컴 선제 SGOV 대피, ③ `STRUCTURAL_SHOCK` 피해 종목 48h 매수 Veto, ④ FOMC/CPI/NFP 직전 12h 스탠드다운 & VIX≥35 공격 스윙 동결)을 집행합니다.
   - **Shadow 검증 모드 & 예측 성적표**: 실전 투입 전 `WAR_ROOM_INTEGRATION_MODE="shadow"`로 운용하며 실주문을 일절 건드리지 않고 가상 개입만 `war_room_shadow_log`(**1,614건 누적**)에 박제하고 7일 뒤 선행수익률로 자동 채점하며, 30일·90일 거시 예측도 `war_room_forecast_scorecard`로 사후 채점합니다.

---

### 5.6 신뢰 경계 밖의 AI: `AIRebalanceGuard` & 자본 인지형 1주 매수가능성(`Capital-Aware Sizing`)

```mermaid
flowchart LR
    A["1️⃣ 후보군 제약 & 자본 필터<br/>candidate_universe + 1주 매수가능성<br/>+ War Room 섹터 틸트"] --> B["2️⃣ 구조화 출력 강제 (Tier 3)<br/>Pydantic response_schema<br/>(추가/제외/비중/한국어 근거)"]
    B --> C["3️⃣ 브로커 실재성 & VI 2차 검증<br/>(_validate_adds)<br/>현재가>0 · 종목명 대조 · 1주 매수검증"]
    C --> D{"4️⃣ AIRebalanceGuard<br/>(Pure Deterministic Check)<br/>회전율 ≤ 20% · 변동 ≤ 10%p<br/>DEFCON 총주식 상한 준수?"}
    D -- "통과 (OK)" --> E["승인 대기 (PROPOSED) 또는<br/>자율 반영 (Autonomous)"]
    D -- "위반 (0.1%p라도 초과)" --> F["🚫 임의 보정(Clamp) 없이<br/>제안 통째로 반려 (REJECTED)"]
```

- **왜 Clamp(잘라서 맞추기) 대신 전면 반려(Reject)를 택했는가? ([`core/ai_rebalance_guard.py`](../core/ai_rebalance_guard.py))**:
  - 비중 초과분을 코드가 몰래 잘라 맞추면 전체 비중 합이 깨지고, **DB에 남는 LLM의 서술 근거(`rationale`)와 실제 반영 숫자가 모순되어 감사 무결성(Audit Integrity)이 파괴**됩니다. 단, 기존 포트폴리오가 이미 DEFCON 공격 주식 상한을 넘고 있는 상태에서 비중을 점진적으로 줄이는 방향(Gradual Reduction)의 제안은 과잉 반려를 막기 위해 허용하는 정교한 예외 규칙까지 레드팀 테스트로 검증했습니다.
- **자본 인지형 포트폴리오 사이징 (`Capital-Aware Sizing`, [`core/portfolio_agent.py`](../core/portfolio_agent.py))**:
  - 계좌 총자산 대비 최소 종목당 배분액(`250,000원`, 최소 분산 하한 4종목)으로 동적 최대 종목 수를 계산하고, 후보군 스크리닝과 제안 검증 단계에서 **목표 비중 기준 1주 매수가능성(1-Share Affordability)**을 사전 검증해 소액 계좌의 `0주 주문` 결함을 원천 차단했습니다.

---

### 5.7 3계층 ETF 인텔리전스 라우터 & 자기학습(Self-Learning) 영구 캐시

- **3계층 라우팅 해결책 ([`core/news/etf_mapper.py`](../core/news/etf_mapper.py))**:
  1. **`SINGLE_STOCK` (단일 기초자산 ETF)**: `TSLW`, `NVDY`, `AMZY` 등은 기초자산 개별주(`TSLA`, `NVDA`, `AMZN`)의 뉴스 감성과 월가 컨센서스 상승여력을 **100% 프록시 상속**(재귀 깊이 `_depth=1` 제한).
  2. **`THEMATIC` (섹터/테마/레버리지 ETF)**: `SOXL`, `SMH`, `OZEM` 등은 핵심 앵커 기업 2~3개(`NVDA`, `TSM`, `AVGO` 등)의 뉴스·목표가를 `asyncio.gather`로 병렬 조회해 가중 평균 상속.
  3. **`BROAD_INDEX` (대표지수/배당/채권 ETF)**: `SPY`, `QQQ`, `SCHD`, `SGOV` 등은 개별 기업 뉴스 호출을 생략해 비용을 절감하고 매크로·기술 추세에만 집중.
- **방어적 자기학습(Self-Learning) 영구 캐시**: 정규식 단어 경계와 `quoteType`으로 개별주 오분류를 방어한 뒤, 미등록 ETF는 **단 1회 Gemini 분류 후 [`data/etf_intelligence_map.json`](../data/etf_intelligence_map.json)에 영구 저장**해 2회차부터 비용 `$0`·`O(1)`으로 라우팅합니다.

---

### 5.8 5-데몬 프로세스 격리(`isa`/`real`/`mock`/`meritz` + `intel-master`) 및 멀티 페이지 관제 허브

- **물리적·논리적 완전 격리 ([`core/profile_manager.py`](../core/profile_manager.py), [`core/lock.py`](../core/lock.py))**:
  - 4개 계좌 + 1개 공유 인텔/미래전략실 데몬을 **프로필 환경 파일(`.env.{profile}` + 공용 `.env.war_room`)**, **독립 SQLite WAL DB(`jarvis_{profile}.db` / `jarvis_intel.db`)**, **커널 배타적 파일 락(`fcntl.flock(LOCK_EX | LOCK_NB)`)**, **인증 토큰 캐시(`app_key` 해시 검증)**, **포트(`:8800~:8803` / `:8501~:8504`) & `tmux` 세션**으로 100% 분리했습니다.
- **6개 페이지 관제 UX & 원격 접속 대응 ([`app.py`](../app.py), [`pages/0_계좌_마스터.py`](../pages/0_계좌_마스터.py), [`ui/url_utils.py`](../ui/url_utils.py))**:
  - 전략 백테스트([`pages/5_전략_백테스트.py`](../pages/5_전략_백테스트.py))와 미래전략실([`pages/4_미래전략실.py`](../pages/4_미래전략실.py))을 독립 페이지로 분리해 관제 동선을 정리했고, 프로필별 통화(KRW/USD) 자동 포맷팅과 Tailscale MagicDNS·리버스 프록시(`X-Forwarded-Host`/`Proto`)·IPv6 환경에서도 깨지지 않는 동적 대시보드 URL 빌더(`ui/url_utils.py`)를 구축했습니다.

---

## 6. 실전 운영 & 복기 기반 트러블슈팅 (STAR 기법 8대 실전 사례)

> [!danger] **면접관이 가장 깊이 파고드는 파트: "직접 운영하면서 겪은 가장 치명적인 장애나 버그는 무엇이었나요?"**
> 로컬 테스트만 돌려본 지원자는 절대 겪을 수 없는 **2.5개월+ 실전 장중 무중단 운영과 13,890건 전수 복기 감사, 그리고 적대적 레드팀 검증**에서 직접 발굴·해결한 8가지 STAR 스토리입니다.

### 🔥 사례 1. 멀티 계좌 동시 구동 시 KIS 웹소켓 세션 충돌과 유휴 시간 Staleness 데드락 해결
- **Situation**: 실전 계좌(`real`)와 절세 계좌(`isa`)를 동시 구동하자 두 프로세스가 번갈아 웹소켓 강제 종료(Kick)에 걸리고, 장중 한산한 시간대에는 `ws_stale` 게이트가 작동해 매매가 영구 차단되는 데드락 발생.
- **Task**: KIS 웹소켓이 계좌가 아닌 **HTS ID 단위** 단일 세션 제약이 있고, 표준 Ping/Pong 대신 자체 `tr_id="PINGPONG"` JSON 텍스트를 보내는데 유휴 시간에 `WS_STALENESS_THRESHOLD_SEC(120초)`를 초과해 단절로 오판하고 있었음.
- **Action ([`core/websocket_client.py`](../core/websocket_client.py))**: ① `PINGPONG` JSON 즉시 에코 + 소켓 `OPEN` 중 **30초 자체 하트비트 루프(`_heartbeat_loop`)** 구축, ② 주 계좌(`real`)만 WS 독점 구독하고 보조 계좌(`isa`, `mock`)는 REST 대조 모드로 분리, ③ `ws_stale` 상태에서도 보유 종목 손절/익절(`exit_guard`)은 게이트 위에서 정상 집행되도록 분리.
- **Result**: 다중 계좌 2.5개월+ 무중단 구동 중 WS 세션 충돌·유휴 데드락 **0건** 달성.

---

### 🔥 사례 2. 83사이클(3일) 동안 특정 2종목만 매수 신호가 0건이었던 '조용한 기아(Starvation)' 버그
- **Situation**: 에러 로그가 단 한 줄도 없었지만, 직접 만든 **매매 복기(`ui/replay.py`)**로 83사이클 `decision_log`를 감사하던 중 리스트 뒤쪽 2종목만 3일 내내 시그널 강도가 매수 임계값(`0.5`)을 한 번도 넘지 못한 이상 현상 발견.
- **Task**: KIS 모의투자 초당 1건 호출 제한을 지키려 30분봉 백필을 사이클당 3종목으로 제한했는데, 실제 API 호출 여부가 아니라 **루프 순회 순서대로 무조건 예산을 차감**해 캐시가 충분한 앞 종목들이 예산을 다 써버리고 뒤쪽 종목은 30분봉 데이터(가중치 45%)를 영구히 받지 못하는 기아 상태 발생.
- **Action ([`core/intraday.py`](../core/intraday.py))**: 실제 KIS API 호출이 일어난 순간에만 `consume()`으로 예산을 차감하는 **`BackfillBudget` 상태 객체** 도입.
- **Result**: 전 종목 30분봉 균등 수신 달성 및 **"에러를 뱉지 않고 조용히 기회를 잃는 금융 버그는 로그가 아니라 전수 복기 스냅샷에서만 잡힌다"**는 교훈 확립.

---

### 🔥 사례 3. 국내장 초기 `-10.45%` 손실 돌파 ➔ 3년 백테스트 `+323.68%` & Profit-Lock 래칫·본전 보호 정합
- **Situation**: 초기 스윙 알고리즘이 6개월 백테스트에서 `-10.45%`(손절 35회) 손실을 기록했고, 이후 실전 운용 감사에서도 ① 고ATR 종목 트레일링 미무장, ② 1차 분할익절 후 하락 전환 시 잔여 물량이 `-6%` 손절까지 추락하는 수익 반납, ③ AI 목표비중 하향 시 과대비중 방치 현상이 포착됨.
- **Task**: 역추세 연쇄 손절(Whipsaw) 차단과 동시에, **실전 엔진과 백테스터의 청산·밴드 로직을 1:1 함수 수준으로 완전 일치**시켜야 했음.
- **Action ([`core/exit_guard.py`](../core/exit_guard.py), [`core/signal_engine.py`](../core/signal_engine.py), [`core/backtest/engine.py`](../core/backtest/engine.py))**:
  1. 손절 5일 쿨다운·확정 하락추세 매수 차단·상승추세 50% 분할익절 도입으로 6개월 **`-10.45%` ➔ `+33.46%`**(손절 35회 ➔ 10회) 턴어라운드.
  2. 이어서 **무장 상한(`+6.5%`/`+12%`) + 국면 조건부 계단식 Profit-Lock 래칫(30/45/60%) + 1차 분할익절 후 하락전환 본전 보호(`TRAILING_BREAKEVEN_EXIT`, `+0.3%`) + `compute_ceiling_weight` 상대 상한(1.8x)**을 실전과 백테스트에 동시 이식하고 회귀 테스트([`tests/test_kr_sell_improvements.py`](../tests/test_kr_sell_improvements.py)) 구축.
- **Result**: 3년(`2023~2026`) 국내 대형주 5종목 백테스트에서 **`+323.68%` (CAGR `+64.62%`, MDD `-22.29%` vs KODEX 200 `-50.70%`, Sharpe `1.74`)** 달성.

---

### 🔥 사례 4. 미국장 `Dual-Sortino Top-1` 과회전·배당락 손절 오인 돌파 ➔ `3-Sleeve` 실전 1:1 정합 완성
- **Situation**: 초기 미국장 전략(`Dual-Sortino Top-1`)은 95회 전량 교체로 양도세 부담이 과도했고, `3-Sleeve` 실전 도입 이후에도 ① 고배당 ETF 배당락일 주가 하락을 실전 일봉에서 손절로 오인할 위험, ② 메리츠 잔고 응답 키 불일치 및 거래소 코드(`NASD`/`NYSE`/`AMEX`) 미스매치, ③ 손실 종목 바닥 강제 매도 이슈가 확인됨.
- **Task**: 백테스터와 실전 엔진이 동일한 배당 포함 Total-Return 가드·10일 쿨다운·NAV 필터·리밸런싱 규칙을 실행하도록 1:1 동기화해야 했음.
- **Action ([`core/us_market/strategy.py`](../core/us_market/strategy.py), [`core/us_market/rebalance.py`](../core/us_market/rebalance.py), [`core/engine.py`](../core/engine.py))**:
  1. `User Core 3-Sleeve (65/30/5)` SSOT 추출 + 실전 메리츠 일봉에 `adj_close`/`dividends`를 병합해 `entry_opened_at` 기준 실시간 TR 인컴 가드 및 10일 쿨다운·`Close >= SMA20` 매수 게이트 강제.
  2. 메리츠 거래소 코드 불일치 자동 해석·DB 영속화, `available_usd` 다중 키 정규화, `EXCESS_LOSS_LOCKED`·`0% STANDBY` 도입.
- **Result**: 3년 순수 USD 백테스트 **세전 `+126.14%`(Sharpe `1.72`, MDD `-15.59%`)**, 배당세 15% 차감 후 **IS `+68.1%` / OOS `+29.6%`**, 소액 `$10,000` 계좌 **`+112.44%`(Sharpe `1.59`)** 검증 및 통합 테스트([`tests/test_us_3sleeve_integration.py`](../tests/test_us_3sleeve_integration.py)) 완성.

---

### 🔥 사례 5. 4개 계좌 LLM 중복 호출 · 저점수 뉴스 무한 재분석 · Gemini `429` 월간 한도 초과 해결
- **Situation**: 4개 계좌를 상시 가동하자 동일 종목 뉴스를 4번 중복 분석하고, 75점 미만 미장 기사를 30분마다 재채점해 Gemini API 월간 한도(`429 Monthly Spending Cap`)에 도달, 지수 백오프 대기로 사이클이 지연됨.
- **Task**: 중복 호출과 저점수 재분석을 구조적으로 제거하고, 단순 분류를 무료 로컬 SLM으로 오프로딩하며, `429` 한도 초과 시 즉시 Fallback 모델로 전환하는 FinOps 아키텍처가 필요했음.
- **Action ([`core/intel/`](../core/intel/), [`core/llm/decision_provider.py`](../core/llm/decision_provider.py), [`core/llm/gemini_provider.py`](../core/llm/gemini_provider.py))**:
  1. `intel-master` 단일 데몬 + 2단계 `EventDeduper` 도입 및 **75점 미만 저점수 기사도 Event Node로 영속화**(`9,867` Aliases ➔ `7,213` Event Nodes).
  2. A/B 벤치마크 승자 **`laya-router` 로컬 SLM**을 `ShadowDecisionRouter` 검증 후 실전 승격.
  3. `_is_credit_exhausted_402()`에 `429 monthly spending cap` 패턴을 통합해 백오프 없이 `gemini-3.6-flash`로 Fast-Fallback, `UsageTracker` 주간 `$1.50` 서킷브레이커 구축.
- **Result**: 3주 실운영 **8,422건 중 83.0%(6,992건)를 로컬 `$0`(평균 21.0ms)**로 처리, **주간 API 실비용을 `$0.81~$1.20`(전 주 `$1.50` 이하)**으로 통제.

---

### 🔥 사례 6. 미래전략실 Mode 2/3 실전↔백테스트 정합성 결함 적발 및 적대적 레드팀(Red-Team) 보안·견고성 검증
- **Situation**: 미래전략실 Mode 2/3를 구현한 뒤 자체 레드팀(Red-Team) 감사를 수행하자, ① KR과 US의 VIX 방어 임계치가 단일 키에 묶여 간섭하는 문제, ② 백테스트에 반영된 `VIX >= 35` 패닉 동결·`HYG/IEF Z` 폴백·`USD/KRW 5일 급등`이 실전 정책 경로에서 일부 누락된 괴리, ③ `summarize_shadow_audit`의 연산자 우선순위 버그, ④ 프로필 전환 시 공용 War Room API 키(`.env.war_room`)가 유실될 위험, ⑤ 유튜브 URL 입력을 통한 SSRF 및 외부 API `NaN`/`Inf` 포이즈닝 위협을 사전에 적발.
- **Task**: 실전 자금에 거시 정책을 연결하기 전에 백테스트-실전 100% 정합성과 적대적 입력·장애 내성을 코드와 테스트로 봉인해야 했음.
- **Action ([`core/war_room/policy.py`](../core/war_room/policy.py), [`core/profile_manager.py`](../core/profile_manager.py), [`tests/test_war_room_redteam.py`](../tests/test_war_room_redteam.py), [`tests/test_war_room_mode23_redteam.py`](../tests/test_war_room_mode23_redteam.py))**:
  1. `WAR_ROOM_KR_MACRO_VIX_STRESS` / `WAR_ROOM_US_MACRO_VIX_DEFENSIVE` 독립 분리, `VIX>=35` 동결·`HYG/IEF Z`·`USD/KRW`·동적 코어 익절(`0.15->0.20`) 실전↔백테스트 1:1 정렬.
  2. 유튜브 URL 도메인 화이트리스트(`youtube.com`) SSRF 방어, `compute_war_room_policy`의 `NaN`/`Inf`/손상 타입/시계 스큐 방어, DB 장애 시 Fail-Open 중립 폴백, 프로필 전환 시 `.env.war_room` 자동 보존 구현.
- **Result**: 적대적 레드팀 테스트 17개 시나리오 전원 통과 및 `shadow` 모드에서 **1,614건 가상 개입을 실주문 변조 0건(Zero-Mutation)**으로 안정 검증 중.

---

### 🔥 사례 7. 테스트 중 실계좌 주문 위험 원천 차단(`conftest.py`) & KIS POST `hashkey=None` 헤더 크래시 방어
- **Situation**: ① 활성 프로필이 `meritz` 실전인 상태에서 `pytest` 실행 시 모킹 누락 경로가 실 브로커 API를 칠 잠재적 위험이 발견되었고, ② KIS 일시 한도 초과로 `/uapi/hashkey`가 `HASH` 없이 응답하자 `headers["hashkey"] = None`이 `aiohttp` 헤더 직렬화 예외(`TypeError`)를 유발.
- **Action ([`tests/conftest.py`](../tests/conftest.py), [`core/kis_client.py`](../core/kis_client.py))**: ① `conftest.py`의 `autouse=True` 전역 픽스처(`safe_test_environment`)로 모든 테스트에서 `SHADOW_MODE=True` 강제, ② `get_hashkey()` 스로틀링+1회 재시도 및 `None` 헤더 주입 방어 가드 추가.
- **Result**: 어떤 `.active_profile` 상태에서도 테스트 중 실주문 전송 가능성 **0%** 보장 및 KIS POST 헤더 예외 원천 제거.

---

### 🔥 사례 8. KRX 호가단위(Tick Size) 주문 거부, `pandas_ta` CCI 수식 버그 적발, 메리츠 HTTP 500 어댑터
- **KRX 호가단위 & 대체공휴일 ([`core/utils/tick_size.py`](../core/utils/tick_size.py), [`core/utils/krx_calendar.py`](../core/utils/krx_calendar.py))**: 가격대(1원~1,000원) 및 ETF 5원 단위 호가 규칙을 주문 직전 강제 보정(`adjust_to_tick_size`)하고 대체공휴일 반영 KRX 영업일 캘린더 내장.
- **서드파티 `pandas_ta` CCI 버그 적발 ([`core/indicators.py`](../core/indicators.py))**: 복기 원시 지표 검증 중 `pandas_ta.cci()`의 평균절대편차(MAD) 괄호 오류로 지표가 수백 배 왜곡되는 버그를 발견해 표준 수식($\text{CCI} = \frac{\text{TP} - \text{SMA}(\text{TP})}{0.015 \times \text{MeanDev}}$)으로 직접 대체.
- **메리츠 OpenAPI 이기종 규격 돌파 ([`core/meritz_client.py`](../core/meritz_client.py))**: 12자리 HEX `mac_address` 헤더 필수 요구(`IGW50024`)와 비즈니스 에러까지 `HTTP 500`으로 내려보내는 규격을 `MeritzApiError` 어댑터로 추상화.

---

## 7. 정량적 검증(297 Tests) · 국내/미국 3년 백테스팅 & Mode 3 최적화 · 실운영 텔레메트리

### 7.1 자동화 테스트 스위트 (`pytest` 297개 단위·통합·레드팀 테스트 전원 통과 / 39개 모듈)

| 테스트 도메인 | 주요 검증 파일 (`tests/`) | 핵심 검증 시나리오 |
| :--- | :--- | :--- |
| **미래전략실 · Mode 2/3 · 적대적 레드팀** | `test_war_room.py`, `test_war_room_redteam.py`, `test_war_room_mode23.py`, `test_war_room_mode23_redteam.py` | 4계절 국면 · 7대 쇼크 Z-Score 선동 판독 · 관세청 XML 오류 분류 · Stale Primary 강등 · **유튜브 SSRF 차단 · NaN/Inf 포이즈닝 · SQLite WAL 동시성/SQLi · Shadow Zero-Mutation · DB 장애 Fail-Open · KR/US 백테스트 1:1 정합 · `.env.war_room` 키 보존** |
| **국내 수급 · 레짐 · 청산 정합 · WS 스트림** | `test_kr_sell_improvements.py`, `test_flow_signals.py`, `test_market_regime.py`, `test_market_stream.py`, `test_signal_engine_v2.py` | **Profit-Lock 래칫 · 20SMA 추세 정합 · 1차 분할익절 후 본전 보호(`TRAILING_BREAKEVEN_EXIT`) · 상대 밴드 상한(1.8x)**, Layer A/B 수급, `RISK_OFF` 차단, 1분 롤링 `SURGE`/`PLUNGE`, 비대칭 악재 Veto |
| **미국장 3-Sleeve · 발굴 · 멀티 브로커** | `test_us_3sleeve_integration.py`, `test_us_market.py`, `test_overseas_pipeline.py`, `test_meritz_client.py`, `test_meritz_overseas.py`, `test_meritz_shadow_engine.py`, `test_meritz_websocket.py` | 3-Sleeve(65/30/5) 목표비중 및 Risk-Off `SGOV` 대피, 배당락 포함 TR/NAV 가드 & 10일 쿨다운, 메리츠 거래소 자동 해석, 5-Factor 글로벌 발굴, `EXCESS_LOSS_LOCKED`, 순수 USD 리밸런싱 |
| **AI FinOps · 로컬 SLM · 가드레일** | `test_intel_daemon.py`, `test_intel_event_deduper.py`, `test_llm_usage_tracker.py`, `test_gemini_provider_routing.py`, `test_capital_aware_portfolio.py`, `test_etf_intelligence.py`, `test_hybrid_portfolio_agent.py` | `intel-master` 종목 합집합 수집, 2단계 Event Node 병합, 주간 `$1.50` 예산 서킷브레이커, `429` Fast-Fallback & `laya-router` Shadow/Active 라우팅, 자본 인지형 1주 매수가능성, `AIRebalanceGuard` 반려, 3계층 ETF 상속 |
| **백테스터 · 손익(TWR) · 격리 · UI** | `conftest.py`, `test_backtest.py`, `test_pnl.py`, `test_pnl_dividends.py`, `test_analytics.py`, `test_exclusion_and_sync.py`, `test_profile_manager.py`, `test_ui_currency.py`, `test_ui_url_utils.py` | 전역 `SHADOW_MODE=True` 격리, 수수료·거래세·슬리피지 정합성, TWR & 배당 Total Return, 멀티 프로필 격리, KRW/USD 통화 포맷팅 & MagicDNS/프록시 동적 URL 생성 |

---

### 7.2 국내장 스윙 전략 백테스팅 & War Room Mode 3 3년 최적화 성과

- **검증 기준 ([`core/backtest/engine.py`](../core/backtest/engine.py))**: 미래 참조 편향(Look-ahead Bias) 완전 배제(`df.iloc[:idx+1]` 인과 슬라이싱, 매크로 시계열 `shift(1)`), 슬리피지(`0.05%`) + 수수료(`0.015%`) + 국내 증권거래세(`0.18%`) 실질 차감.

#### (1) 3년 장기 벤치마크 (`2023-11-27 ~ 2026-11-27`, 초기자본 `10,000,000원`, 순수 일봉)

| 포트폴리오 / 벤치마크 | 누적 수익률 | CAGR | **MDD** | **Sharpe** | **Sortino** | 승률 / 손익비 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| KODEX 200 (`069500`) | `+129.07%` | `+33.34%` | `-50.70%` | `0.82` | — | — |
| TIGER 미국S&P500 (`360750`) | `+63.68%` | `+18.65%` | `-19.32%` | `0.93` | — | — |
| **국내 대표 대형주 5종목 균등** | **`+323.68%`** | **`+64.62%`** | **`-22.29%`** | **`1.74`** | **`2.33`** | **71.6% / 8.47** |
| 국내 실전 활성 9종목 (목표비중) | `+50.05%` | `+15.02%` | `-17.63%` | `0.61` | `0.78` | 63.6% / 1.82 |

> *대표 대형주 5종목: `005930`(삼성전자), `000660`(SK하이닉스), `005380`(현대차), `017670`(SK텔레콤), `006800`(미래에셋증권). 대형 주도주 유니버스에서는 트레일링 분할 익절(65회)과 손절 방어(21회)가 맞물려 `KODEX 200` 대비 낙폭을 절반 이하(`-22.29%` vs `-50.70%`)로 줄이며 압도적 알파를 창출했습니다. 반면 중소형주·채권·배당 혼합 포트폴리오에서는 낙폭 방어(`-17.63%`)는 유효했으나 횡보 구간 손절 회전이 잦아, **전략 파라미터만큼 유니버스 선정이 성과를 좌우한다**는 객관적 한계까지 투명하게 규명했습니다.*

#### (2) 중단기 개선 추이 & War Room Mode 3 3년 인과 IS/OOS 최적화 ([`scripts/optimize_war_room_mode3.py`](../scripts/optimize_war_room_mode3.py))
- **초기 ➔ 개선 턴어라운드 (6개월 9종목)**: 손절 **35회 ➔ 10회(-71.4%)**, 누적 수익률 **`-10.45%` ➔ `+33.46%`** (벤치마크 `+5.79%`, Sharpe `2.03`, Sortino `2.39`), 1년 구간 **`+101.14%`** (Sharpe `1.96`, Sortino `2.45`).
- **War Room Mode 3 3년 IS/OOS 그리드 검증**: 전 매크로 지표 1거래일 선행 시프트(`shift(1)`) 인과 제약 하에 평시 상승추세 분할익절 `0.40`, 스트레스 구간(`VIX>=28`, `HYG/IEF Z<=-2.0`, `USD/KRW 5일 >=+2.5%`) 매수 문턱 `0.62` · 매수 크기 `0.50x` · 분할익절 `0.70` · `VIX>=35` 동결 파라미터를 도출하여 **3년 KR 위험조정성과 개선(Sharpe `1.64 -> 1.77`, Sortino `1.88 -> 2.07`)**을 검증하고 [`core/config.py`](../core/config.py) 기본값으로 반영했습니다.

---

### 7.3 미국장 3-Sleeve 전략 3년 순수 USD 백테스팅 성과 ([`core/backtest/us_strategy.py`](../core/backtest/us_strategy.py))

- **엄격한 검증 조건**: 실제 메리츠 포트폴리오 활성 14종목(`WMT`, `NVDA`, `SCHD`, `OZEM`, `AMZN`, `ANT`, `QDTY`, `TSLW`, `CHPY`, `NVDY`, `AMZY`, `SDTY`, `YANT`, `SGOV`) 대상, **3년(`2023-11-27 ~ 2026-11-27`) 순수 달러(USD) 기준**, 초기자본 `$100,000`, 수수료 `0.015%`, 슬리피지 `0.05%`, **정수 1주 체결**, 배당락일 현금 배당 재투자, **미상장 종목은 실제 상장 및 워밍업 이후부터만 인과적(Causal) 편입**.
- **과적합 검증**: 전체 3년을 **전반기 1.5년(IS: `2023-11-27 ~ 2025-05-27`)**과 **후반기 1.5년(OOS: `2025-05-27 ~ 2026-11-27`)**으로 분리 검증 + 리밸런싱 주기 10~30거래일 민감도 + **`$10,000` 소액 계좌(정수 1주)** 재검증.

#### (1) 세전 기준 (3년 전체, `$100,000` 시작)

| 전략 | 총수익률 | CAGR | MDD | Sharpe | Sortino | 배당수익률 | 실현수익률 | 평가손익률 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| VOO (배당 재투자) | `+66.36%` | `+18.54%` | `-18.67%` | `0.92` | `0.89` | `+5.17%` | `0.00%` | `+61.19%` |
| QQQ (배당 재투자) | `+69.93%` | `+19.39%` | `-22.74%` | `0.74` | `0.71` | `+2.32%` | `0.00%` | `+67.62%` |
| 기존 Dual-Sortino Top-1 | `+184.16%` | `+41.77%` | `-16.23%` | `1.39` | `1.49` | `+26.70%` | `+150.06%` | `+7.40%` (95회 교체) |
| 기존 Live Meritz (단일 트레일링) | `+99.42%` | `+25.95%` | `-13.77%` | `1.56` | `1.62` | `+20.11%` | `+69.95%` | `+9.36%` |
| **3-Sleeve (User Core 65/30/5)** | **`+126.14%`** | **`+31.35%`** | **`-15.59%`** | **`1.72`** | **`1.72`** | **`+35.72%`** | **`+13.15%`** | **`+77.27%`** |
| 3-Sleeve (50/50 분산 코어 대안) | `+115.65%` | `+29.28%` | `-15.91%` | `1.65` | `1.65` | `+33.62%` | `+16.24%` | `+65.79%` |

#### (2) 미국 배당소득세 15% 원천징수 후 & IS / OOS 구간 검증

| 구분 (`$100,000` 세후 기준) | 3년 총수익률 | MDD | Sharpe | 배당% | 실현% | 평가% | **IS (전반 1.5년)** | **OOS (후반 1.5년)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| VOO (DRIP) | `+65.45%` | `-18.69%` | `0.91` | `+4.38%` | `0.00%` | `+61.07%` | `+32.3%` | `+25.0%` |
| QQQ (DRIP) | `+69.64%` | `-22.73%` | `0.74` | `+1.97%` | `0.00%` | `+67.67%` | `+35.0%` | `+25.5%` |
| **3-Sleeve (User Core)** | **`+116.89%`** | **`-15.28%`** | **`1.63`** | **`+30.23%`** | **`+12.05%`** | **`+74.60%`** | **`+68.1%`** | **`+29.6%`** |
| 3-Sleeve (50/50 분산 코어) | `+111.49%` | `-16.08%` | `1.60` | `+27.59%` | `+16.31%` | `+67.59%` | `+65.4%` | `+27.1%` |

- **소액 계좌 현실성 검증**: 초기자본 **`$10,000` (정수 1주 제약)** 세후 백테스트에서도 `3-Sleeve (User Core)`는 **총수익률 `+112.44%`, MDD `-15.04%`, Sharpe `1.59`**를 유지했습니다.
- **집중 리스크 객관적 인식**: `User Core` 모드는 코어 내 `WMT` 비중(전체 약 51.5%)의 상승 기여가 크다는 한계를 투명하게 인지하고, 개별주 집중도를 낮추고자 할 때 즉시 전환 가능한 **`US_CORE_WEIGHT_MODE="blend_50_50"`(세후 `+111.49%`, Sharpe `1.60`)** 대안을 함께 설계·검증했습니다.

---

### 7.4 실전 프로덕션 운영 텔레메트리 요약 (`2026-09-22 ~ 2026-12-11`)

| 프로필 / 데몬 | 운영 기간 | 누적 사이클 | 전수 감사 · 인텔 로그 | 실체결 (`fills`) | 핵심 역할 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`isa` (KIS 절세 적립식)** | 2026-10-06 ~ 현재 | 571 | 2,518건 (`decision_log`) | 78건 | `ACCUMULATION_MODE=True`, REST 대조 모드 |
| **`real` (KIS 실전 스윙)** | 2026-10-06 ~ 현재 | 575 | 3,767건 (`decision_log`) | 156건 | 실시간 체결·시세·프로그램 WS 독점, 수급/레짐/Profit-Lock 스윙 |
| **`mock` (KIS 모의투자)** | 2026-09-22 ~ 현재 | 784 | 5,234건 (`decision_log`) | 280건 | 신규 전략·발굴·리밸런싱 선행 검증 |
| **`meritz` (메리츠 미국 실전)** | 2026-11-06 ~ 현재 | 641 | 2,371건 (`decision_log`) | 28건 | 순수 USD 3-Sleeve(배당 TR 가드), 5-Factor 글로벌 발굴 |
| **`intel-master` (공유 인텔)** | 2026-11-24 ~ 현재 | 상시 30m | 7,213 사건노드 / 9,867 Alias / 350 리포트 | — | **8,422건 추론 중 83.0% 로컬 `$0`**, 주간 비용 `$0.81~$1.20` |
| **└ 미래전략실 (War Room)** | 2026-12-07 ~ 현재 | 1h / 6h | 17 브리핑 · 386 쇼크 · 628 유튜브 팩트체크 · **1,614 Shadow 로그** | — | 거시 4계절 국면 · 7대 쇼크 Z-Score 판독 · Mode 2/3 Shadow 검증 |
| **합계** | **2.5개월+ 무중단** | **2,571** | **13,890건 매매 판단 + 1,614건 Shadow 검증** | **542건** | **5-데몬 `flock`·SQLite WAL 완전 격리** |

---

## 8. 대기업 금융권 AI 직무 실전 꼬리질문(Follow-up Q&A) 완벽 방어집

> [!example] **면접장 활용 팁 (Obsidian 접기/펼치기 지원)**
> 대기업 금융권(증권·은행·카드·자산운용) AI/원장/플랫폼 면접에서는 **겉핥기 질문(Depth 1) ➔ 설계 근거 추궁(Depth 2) ➔ 극한 엣지 케이스 공격(Depth 3)** 순서로 꼬리질문이 들어옵니다. 아래 5개 주제(15문항)를 소리 내어 연습해 보세요.

---

### 🏛️ 주제 A. 분산 시스템 · 비멱등성 주문 복구 · DB 아키텍처

> [!question]- **Q1-1 (Depth 1). 주문 API를 호출한 직후 네트워크 타임아웃이 나거나 서버가 죽으면, 재기동 시 중복 주문을 어떻게 막나요?**
> **답변**: 한국투자증권과 메리츠 주문 API는 클라이언트가 지정하는 멱등성 키를 지원하지 않습니다. 그래서 **Write-Ahead 주문 의도 상태머신(Order Intent FSM)**을 설계했습니다.
> 1. 네트워크로 주문 패킷을 보내기 직전에 SQLite `order_intents`에 `PENDING` 상태로 의도를 먼저 커밋합니다.
> 2. HTTP 클라이언트에서 조회(`GET`)만 지수 백오프 재시도를 허용하고, 주문(`POST`)은 타임아웃이 나도 **절대 자동 재시도하지 않도록** 막았습니다.
> 3. 프로세스 재기동 시 신규 매매 루프를 돌기 전에 반드시 [`run_startup_reconciliation()`](../core/reconciliation.py)을 실행해 미결 의도를 브로커 체결내역(해외는 기간 폴백 포함)과 대조해 최종 상태를 확정한 뒤에야 매매를 재개합니다.

> [!question]- **Q1-2 (Depth 2 꼬리질문). 주문 응답을 받기 직전에 서버가 죽어서 DB에 주문번호(`kis_order_no`)가 없다면 어떻게 매칭하나요? 후보가 2건 이상 나오면요?**
> **답변**: **2단계 하이브리드 매칭**을 씁니다. 1순위는 채번 주문번호(`odno`, 앞자리 `'0'` 정규화) 1:1 매칭이고, 주문번호가 비어 있는 경우에만 `종목코드 + 매매구분 + 수량 + 지정가 + 생성시각 ±180초` 조건으로 퍼지 매칭합니다.
> 이때 후보가 정확히 1건이면 확정, 0건이면 미도달(`NOT_SUBMITTED`)로 결론 내리며, **후보가 2건 이상이면 절대 추측하지 않고 `UNKNOWN` 상태로 전환해 사람이 직접 확인할 때까지 해당 종목의 신규 자동 주문을 잠급니다(Lock).**

> [!question]- **Q1-3 (Depth 3 압박질문). 왜 PostgreSQL 대신 SQLite를 썼고, 5개 프로세스가 공유 DB(`jarvis_intel.db`)에 붙을 때 락 경합은 없나요?**
> **답변**:
> 1. **계좌별 DB**: 각 계좌 프로필은 `fcntl.flock` 커널 락으로 **단일 라이터(Single Writer)**만 붙는 구조입니다. 외부 DB 서버를 두면 네트워크 홉과 컨테이너 자체가 단일 장애점(SPOF)이 됩니다. 대신 **프로필별 독립 SQLite WAL 모드**로 엔진 쓰기와 Streamlit 복기 읽기를 논블로킹 분리했습니다.
> 2. **공유 인텔 DB (`jarvis_intel.db`)**: 뉴스·거시·브리핑 테이블은 **`intel-master` 단일 프로세스만 Write**(`InstanceLock` 보장)하고, 계좌별 `war_room_shadow_log` 기록도 짧은 WAL 트랜잭션과 동시성 레드팀 테스트(`test_war_room_mode23_redteam.py`)로 경합·Fail-Open 안전성을 검증했습니다. 수평 확장이 필요해지면 `core/db.py`의 비동기 인터페이스만 `asyncpg`(PostgreSQL)로 교체하면 됩니다.

---

### 🤖 주제 B. AI FinOps · 로컬 SLM 하이브리드 라우팅 · 환각 통제

> [!question]- **Q2-1 (Depth 1). 금융권에서는 LLM의 환각(Hallucination) 때문에 자동매매 적용을 꺼립니다. 어떻게 통제하셨나요?**
> **답변**: **"LLM을 신뢰 경계 밖에 두고, 프롬프트가 아닌 결정론적 파이썬 코드로 통제한다"**가 원칙입니다.
> 1. **유니버스 & 자본 제약**: 정량 스크리닝된 `candidate_universe` 내 종목이면서 계좌 총자산 대비 **1주 매수가 가능한 종목**만 후보로 제공합니다.
> 2. **2차 브로커 실시간 검증 (`_validate_adds`)**: 채택 직전 KIS API로 현재가(`>0`), VI 여부, 실제 한글 종목명 일치를 재검증합니다.
> 3. **결정론적 가드레일 (`AIRebalanceGuard`)**: 총 회전율 20%, 개별 변동 10%p, 편입/제외 각 2종목, **DEFCON별 공격 주식 총노출 상한(85%/65%/50%)** 초과 시 **임의로 깎지(Clamp) 않고 제안 통째로 반려(Reject)**하여 `rationale`과 숫자 간 감사 무결성을 지킵니다.
> 4. **시그널 비대칭 분리**: 매매 시그널에서 뉴스는 방향성 가중합에서 제외하고, 극단적 악재(`SELL & strength >= 0.70`) 시 신규 매수만 막는 **비대칭 Veto**로만 사용합니다.

> [!question]- **Q2-2 (Depth 2 꼬리질문). 로컬 SLM(`laya-router`)을 도입할 때 정확도 저하나 장애 위험은 어떻게 검증하고 배포했나요?**
> **답변**: 프로덕션에 바로 교체하지 않고 **3단계 검증 파이프라인**을 거쳤습니다.
> 1. **오프라인 A/B 벤치마크 ([`scripts/benchmark_open_jev.py`](../scripts/benchmark_open_jev.py))**: 한국어 20건 + 영문 20건 금융 뉴스 골든셋으로 `Laya`, `Von`, `Clef`의 정확도·p50/p95 지연·VRAM을 정량 비교해 승자(`Laya`)를 선정하고, 한글 여부에 따라 `multilingual`/`english`로 자동 분기하는 `laya-router`를 구성했습니다.
> 2. **Shadow Mode 검증 (`ShadowDecisionRouter`)**: Decorator 패턴으로 실제 매매에는 Gemini 결과를 반환하되 백그라운드에서 `laya-router`를 병행 호출해 일치율(`agree`)과 지연시간을 `llm_usage_ledger`에 로깅했습니다.
> 3. **Active 전환 & 자동 폴백**: 검증 통과 후 `active`로 승격했으며, 로컬 모델 추론 중 예외가 나면 즉시 Tier 2 Gemini Fast로 폴백하도록 안전망을 뒀습니다. 그 결과 3주 실운영 **8,422건 중 83.0%(6,992건)를 평균 21.0ms·비용 `$0`**로 처리하며 주간 비용을 `$0.81~$1.20`로 통제했습니다.

> [!question]- **Q2-3 (Depth 3 압박질문). 클라우드 LLM API가 `429`(한도 초과)나 비용 폭주를 일으키면 자동매매 엔진이 멈추지 않나요?**
> **답변**: 두 겹의 FinOps 안전장치를 뒀습니다.
> 1. **429 Fast-Fallback**: `gemini_provider.py`에서 일시적 레이트 리밋과 **월간 지출 한도 초과(`monthly spending cap`)**를 구분해, 한도 초과 시에는 무의미한 지수 백오프 대기 없이 즉시 Fallback 모델로 전환합니다.
> 2. **주간 예산 서킷브레이커 & Graceful Degradation**: `UsageTracker`가 주간 비용 `$1.50` 초과 시 `BudgetExceededError`로 유료 LLM 호출을 차단하더라도, `GeminiProvider`는 `SAFE_HOLD`를 반환하고 미래전략실은 **100% 규칙 기반 브리핑으로 폴백**하며, 트레이딩 엔진은 일봉·30분봉·수급·레짐 기반 결정론적 매매를 무중단으로 이어갑니다.

---

### 🛰️ 주제 C. 미래전략실(War Room) · 선동 판독 · Shadow 검증 & 레드팀 보안

> [!question]- **Q3-1 (Depth 1). 거시 경제 뉴스나 유튜브 여론을 매매에 연결하면 오히려 공포 선동에 속아 바닥에서 팔거나 과최적화되지 않나요?**
> **답변**: 정확히 그 함정을 막기 위해 **3중 방어 구조**를 설계했습니다.
> 1. **Tier 0 절대 우선권 (`fact_checker.py`)**: 유튜브·언론(Tier 2~3)은 절대 공식 통계·실제 시장 가격(Tier 0)을 덮어쓸 수 없습니다. 7대 쇼크 도메인별로 연관 시장 자산의 위험 방향 스트레스 Z-Score를 교차 검증해, 시장이 무반응(`Z < 1.2`)이면 `RHETORIC_NOISE`나 `FALSE_PANIC`으로 감점하고 오히려 **적립식(ISA) 온보딩을 가속(`1.4x`)하는 역발상 밸브**로 활용합니다.
> 2. **100% 결정론적 국면 엔진 (`regime_engine.py`)**: 4계절 국면과 DEFCON 판정은 LLM이 아니라 관세청·ECOS·FRED 공식 통계 기반 파이썬 수식(`$0`)이 결정합니다.
> 3. **48시간 Staleness 중립 폴백**: 거시 브리핑이 48시간 이상 미갱신이거나 DB 오류 시 정책이 자동으로 중립(Fail-Open) 복귀합니다.

> [!question]- **Q3-2 (Depth 2 꼬리질문). 미래전략실 Mode 2/3 정책이 실전에서 실제로 돈을 벌어주는지(Value-Add)는 어떻게 증명하나요?**
> **답변**: 두 가지 정량 검증 루프를 병행합니다.
> 1. **과거 3년 인과 IS/OOS 백테스트 (`scripts/optimize_war_room_mode3.py`)**: 모든 거시 시계열(VIX, HY OAS, HYG/IEF Z, USD/JPY, USD/KRW)에 1거래일 선행 시프트(`shift(1)`)를 걸어 미래 참조 편향을 원천 차단한 뒤 전반 1.5년(IS)과 후반 1.5년(OOS) 양쪽에서 개선되는 파라미터만 채택했습니다(3Y KR Sharpe `1.64 -> 1.77`, Sortino `1.88 -> 2.07`).
> 2. **실시간 Shadow 반사실 검증 (`WAR_ROOM_INTEGRATION_MODE="shadow"`)**: 실전 투입 전 실주문을 전혀 바꾸지 않고 "미래전략실이 개입했다면 매수를 막았거나/익절을 늘렸을 시점"을 `war_room_shadow_log`에 기록합니다(현재 **1,614건 누적**). 7일 뒤 실제 선행 수익률로 개입이 손실을 피했는지(`VALUE_ADD`) 자동 채점한 뒤 근거가 확보된 정책만 승격합니다.

> [!question]- **Q3-3 (Depth 3 압박질문). 외부 거시 API 장애, 악의적 유튜브 URL 입력, NaN 데이터 오염 같은 보안·운영 엣지 케이스는 어떻게 검증하셨나요?**
> **답변**: 별도의 **적대적 레드팀 테스트 스위트([`test_war_room_redteam.py`](../tests/test_war_room_redteam.py), [`test_war_room_mode23_redteam.py`](../tests/test_war_room_mode23_redteam.py))**를 작성해 공격 시나리오를 자동화했습니다.
> - **SSRF 방어**: 유튜브 채널 입력기(`parse_youtube_input`)가 내부 IP나 타 도메인 URL을 차단하고 `youtube.com` 공식 호스트만 허용하도록 검증.
> - **NaN/Inf 데이터 포이즈닝 & Chaos Blackout**: 거시 API가 전면 중단되거나 `NaN`/`Inf`·손상 문자열·미래 시계 스큐를 주입해도 정책 엔진이 크래시 없이 안전한 중립값으로 수렴하는지 검증.
> - **Authoritative-First & Stale Primary 강등**: 공식 1순위 API가 영구 인증 오류(`401/403`)를 내면 Fast-Fail하고, 1순위 데이터가 오래(Stale)되었을 때 신선한 폴백 프로바이더로 승격되는지 검증.

---

### 📈 주제 D. 국내 수급/레짐 퀀트 · 미국 3-Sleeve · 백테스팅 신뢰성

> [!question]- **Q4-1 (Depth 1). 미국장 백테스트에서 `Dual-Sortino Top-1`이 `+184%`인데 왜 수익률이 더 낮은 `3-Sleeve(+126%)`를 실전에 채택하셨나요?**
> **답변**: 실전 투자에서는 백테스트 총수익률보다 **위험조정수익률(Sharpe), 세후 실질수익률, 그리고 운용 지속가능성**이 훨씬 중요하기 때문입니다.
> `Dual-Sortino Top-1`은 3년간 95회 전량 교체하면서 보유 평가손익이 `+7.40%`에 불과했고, 실현이익이 `+150%`에 달해 한국 거주자의 해외주식 양도소득세(22%)와 실전 슬리피지 충격이 컸습니다.
> 반면 **3-Sleeve(User Core 65% + NAV-가드 인컴 30% + SGOV 5~35%)**는 **Sharpe가 `1.39` ➔ `1.72`로 대폭 개선**되었고, 장기 코어 복리(`+77.27%` 평가손익)로 양도세 이연 효과를 얻으면서 인컴 배당(`+35.72%`)과 `SGOV` 방어(`MDD -15.59%`)까지 동시에 확보했습니다.

> [!question]- **Q4-2 (Depth 2 꼬리질문). 고배당 커버드콜 ETF(`NVDY`, `TSLW` 등)의 NAV 잠식과 배당락일 손절 오인은 어떻게 동시에 해결했나요?**
> **답변**: Total-Return(배당 포함)과 Raw Close(배당 제외 실제 주가)를 분리한 **이중 필터(`evaluate_us_income_guard`)**를 적용했습니다.
> - **NAV 잠식 방어**: 인컴 선정 순위는 배당 포함 `Adj Close`로 매기되, **실제 주가(`Raw Close`)가 20일선(`SMA20`) 위에 있을 때만 편입**하고 보유 중 `Close < SMA20 × 0.96` 이탈 시 즉시 청산+10일 쿨다운+`SGOV` 대피를 실행합니다.
> - **배당락일 손절 오인 방지**: 실전 메리츠 일봉에 배당 조정 종가(`adj_close`)·현금 배당을 병합해 **`entry_opened_at` 시점부터의 배당 포함 총수익(TR)**으로 손절(`-6%`)을 판정하므로, 배당락으로 주가만 빠진 정상 구간에서 오작동하지 않습니다.

> [!question]- **Q4-3 (Depth 3 압박질문). 국내장·미국장 백테스트 결과에서 과최적화 위험과 백테스트↔실전 코드 간 괴리는 어떻게 통제했나요?**
> **답변**:
> 1. **과최적화·편중 리스크 투명 검증**: 미국장은 IS(`+68.1%`) / OOS(`+29.6%`) 분리, 배당세 15% 차감, `$10,000` 소액 정수 1주(`+112.44%`, Sharpe `1.59`), `WMT` 편중 완화 대안(`blend_50_50`, 세후 `+111.49%`, Sharpe `1.60`)까지 검증했습니다. 국내장 역시 3년 대형주 5종목(`+323.68%`, MDD `-22.29%`)뿐 아니라 중소형 혼합 9종목(`+50.05%`) 결과까지 함께 비교해 유니버스 의존성을 객관적으로 파악했습니다.
> 2. **구현 괴리(Implementation Drift) 원천 차단**: 실전과 백테스터가 전략 수식을 복붙하지 않고 [`core/us_market/strategy.py`](../core/us_market/strategy.py), [`core/exit_guard.py`](../core/exit_guard.py), [`core/signal_engine.py`](../core/signal_engine.py), [`core/flow_signals.py`](../core/flow_signals.py), [`core/war_room/policy.py`](../core/war_room/policy.py)를 단방향 import하여 1:1 공유하며, 정합성 회귀 테스트(`test_kr_sell_improvements.py`, `test_us_3sleeve_integration.py`, `test_war_room_mode23_redteam.py`)로 보증합니다.

---

### 🌐 주제 E. 실시간 스트림 · 웹소켓 · 멀티 브로커 · 성과 측정(TWR)

> [!question]- **Q5-1 (Depth 1). 실시간 웹소켓 체결통보와 1분 시세 스트림은 어떻게 처리하고, 연결이 끊기면 어떻게 복구하나요?**
> **답변**:
> 1. **AES-256-CBC 동적 복호화**: 체결통보(`H0STCNI0`)는 구독 응답 프레임의 대칭키(`key`)·`iv`를 `tr_id`별로 메모리에 보관해 AES-256-CBC + PKCS7 언패딩으로 복호화합니다.
> 2. **1분 롤링 집계 & 급락 Fast-Path**: 시세(`H0STCNT0`)·프로그램(`H0UPPGM0`) 틱은 순수 메모리 상태 머신(`MinuteFlowAggregator`)으로 1분 버킷 집계하며, 1~3분 내 `-1.5%` 이상 급락 감지 시 30분 사이클을 기다리지 않고 `exit_guard`를 즉시 재평가합니다.
> 3. **이중 안전망**: 단절 시 지수 백오프(2~60초) 재연결 + `PINGPONG` 에코 + 30초 자체 하트비트로 세션을 지키고, 설령 패킷을 유실해도 매 30분 사이클 말미 REST 실잔고 조회(`reconcile_positions`)가 원장을 100% 보정합니다.

> [!question]- **Q5-2 (Depth 2 꼬리질문). KIS와 메리츠처럼 규격이 완전히 다른 두 증권사를 어떻게 통합했고, 입출금이 잦은 실전 계좌 수익률은 어떻게 계산하나요?**
> **답변**:
> 1. **멀티 브로커 어댑터 패턴**: 메리츠는 12자리 HEX `mac_address` 헤더 필수, 비즈니스 에러도 `HTTP 500` JSON 본문(`rsp_cd`)으로 반환, 원화 통합증거금 제외(`intg_marg_iqry_yn='N'`), 거래소 코드(`NASD`/`NYSE`/`AMEX`) 엄격 매칭 등 KIS와 규격이 완전히 다릅니다. `MeritzApiError` 어댑터와 거래소 코드 자동 해석·DB 영속화, `SHADOW_MODE` 드라이런, `conftest.py` 글로벌 격리로 안전하게 통합했습니다.
> 2. **TWR(시간가중수익률) & Total Return**: 적립식(`isa`)·실전 계좌는 중간 입출금 시 단순 자산 증감률이 왜곡됩니다. [`core/pnl.py`](../core/pnl.py)에서 현금 흐름을 분리해 하위 구간 수익률을 기하 연결하는 **TWR**과 배당금(`dividends`)을 합산한 **Total Return**을 구현하고, 대시보드 전반에서 KRW/USD 통화 포맷을 프로필별로 일관 표시합니다.

> [!question]- **Q5-3 (Depth 3 압박질문). 단일 서버에서 5개 데몬을 운영하면서 API 키 보안이나 원격 접속 관제는 어떻게 관리하나요?**
> **답변**: 계좌별 인증 정보는 `.env.{profile}`에, 미래전략실 공용 공식 통계 API 키(관세청·ECOS·FRED·Finnhub)는 `.env.war_room`에 분리해 프로필 전환 시 키 유실이나 계좌 간 혼선을 원천 차단했습니다(`core/profile_manager.py`, `core/war_room/api_keys.py`). 또한 마스터 관제 허브(`:8500`)에서 각 프로필 대시보드 링크를 생성할 때 `localhost` 하드코딩 대신 요청 컨텍스트와 `X-Forwarded-Host`/`Proto` 헤더를 해석하는 [`ui/url_utils.py`](../ui/url_utils.py)를 두어 Tailscale MagicDNS·리버스 프록시 원격 환경에서도 안전하게 관제합니다.

---

> [!summary] **🎯 면접장 최종 마인드셋 체크리스트 (4대 핵심 차별화 포인트)**
> 1. **"이 코드는 왜 이렇게 짰나요?"** ➔ 항상 **"돈이 걸린 무인 시스템에서 실패 시 손실을 막기 위해(Fail-Safe: Order Intent FSM, `UNKNOWN` Lock, Exit-First, Profit-Lock 래칫)"**라는 관점으로 답변을 시작할 것.
> 2. **"AI·여론이 틀리거나 비용이 폭주하면 어떡하나요?"** ➔ **"AI를 신뢰 경계 밖에 두고 `AIRebalanceGuard`(초과 시 클램핑 없이 전면 반려)와 Tier 0 선동 판독기·Shadow 반사실 원장(1,614건)으로 검증하며, `intel-master` + 로컬 `laya-router`로 8,422건 추론의 83.0%를 `$0` 오프로딩하고 주간 `$1.50` 서킷브레이커로 통제했습니다"**라고 실측 수치로 답할 것.
> 3. **"퀀트 전략이 실전에서도 먹히나요?"** ➔ **"실전과 백테스터가 단일 전략 코어(SSOT)를 1:1 공유하며, 국내장은 3년 대형주 `+323.68%`(MDD `-22.29%` vs KODEX 200 `-50.70%`)와 Mode 3 3Y 최적화(Sharpe `1.64 -> 1.77`)를, 미국장은 3-Sleeve + 배당 TR/NAV 가드로 3년 순수 USD 세후 IS/OOS 일관 초과성과(`+116.89%`, Sharpe `1.63`)를 검증했습니다"**라고 답할 것.
> 4. **"한국투자증권 공식 레포랑 뭐가 다른가요?"** ➔ **"공식 레포는 Stateless 단일 기능 SDK 및 MCP 예제이고, 제 시스템은 비멱등성 주문 복구 FSM, 5-데몬 프로세스 격리, 미래전략실 거시·선동 팩트체크 & Shadow 감사, 로컬 SLM FinOps(83% 오프로딩), 297개 자동화·레드팀 테스트, 13,890건 전수 복기를 갖춘 5.2만 줄 Stateful 프로덕션 플랫폼입니다"**라고 명확히 대비시킬 것.
