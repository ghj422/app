import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor

# 1. 페이지 기본 설정 (PC 와이드 화면 최적화)
st.set_page_config(page_title="AI 기반 식단 추천 PC 대시보드", page_icon="🥗", layout="wide")

# 2. 간단한 머신러닝 모델 학습 (과제 시연용 합성 데이터 기반 체지방률/적정감량폭 예측)
@st.cache_resource
def train_ml_model():
    np.random.seed(42)
    n_samples = 500
    # 특성: [성별(0:남, 1:여), 나이, 키, 몸무게, 허리둘레, 활동지수]
    gender = np.random.randint(0, 2, n_samples)
    age = np.random.randint(20, 60, n_samples)
    height = np.random.normal(170, 9, n_samples)
    weight = np.random.normal(70, 14, n_samples)
    waist = weight * 0.8 + np.random.normal(25, 5, n_samples)
    activity = np.random.choice([1.2, 1.375, 1.55, 1.725], n_samples)
    
    X = np.column_stack([gender, age, height, weight, waist, activity])
    # 타겟: AI 예측 권장 칼로리 결손량 (kcal)
    bmi = weight / ((height / 100) ** 2)
    y_deficit = np.clip((bmi - 21) * 45 + (waist - 80) * 5 + np.random.normal(0, 20, n_samples), 200, 700)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y_deficit)
    return model

ml_model = train_ml_model()

# 3. 사이드바: Input (신체 정보 및 컨디션 입력)
with st.sidebar:
    st.header("📋 신체 정보 입력 (Input)")
    gender_str = st.radio("성별", ["남성", "여성"], horizontal=True)
    gender_val = 0 if gender_str == "남성" else 1
    age = st.number_input("나이 (세)", min_value=15, max_value=90, value=28)
    height = st.number_input("키 (cm)", min_value=130.0, max_value=220.0, value=175.0, step=0.5)
    weight = st.number_input("몸무게 (kg)", min_value=35.0, max_value=180.0, value=78.0, step=0.5)
    waist = st.number_input("허리둘레 (cm)", min_value=50.0, max_value=150.0, value=86.0, step=0.5)
    
    activity_map = {
        "거의 운동 안 함 (사무직)": 1.2,
        "가벼운 활동 (주 1~3회 운동)": 1.375,
        "보통 활동 (주 3~5회 운동)": 1.55,
        "활발한 활동 (주 6~7회 운동)": 1.725
    }
    activity_label = st.selectbox("평소 활동량", list(activity_map.keys()), index=1)
    activity_val = activity_map[activity_label]
    
    st.divider()
    st.subheader("🌙 오늘의 컨디션 브리핑")
    sleep_hours = st.slider("전날 수면 시간 (시간)", 3.0, 12.0, 6.5, 0.5)
    stress_level = st.select_slider("스트레스 지수", options=["낮음", "보통", "높음"], value="보통")

# 4. Process: 대사량 연산 및 ML 예측
bmi = weight / ((height / 100) ** 2)
if gender_val == 0:
    bmr = 10 * weight + 6.25 * height - 5 * age + 5
else:
    bmr = 10 * weight + 6.25 * height - 5 * age - 161

tdee = bmr * activity_val

# ML 모델을 통한 적정 칼로리 결손량 예측
input_features = np.array([[gender_val, age, height, weight, waist, activity_val]])
predicted_deficit = ml_model.predict(input_features)[0]

# 수면 부족이나 스트레스 높음 시 목표 칼로리 유연하게 조정 (기획안 Step 01 반영)
condition_adj = 0
condition_msg = "컨디션 양호! 표준 감량 플랜을 유지합니다."
if sleep_hours < 6.0 or stress_level == "높음":
    condition_adj = 150
    condition_msg = "수면 부족/스트레스 감지: 근손실 방지를 위해 목표 칼로리를 150kcal 상향 조정했습니다."

target_calories = max(bmr, tdee - predicted_deficit + condition_adj)

# 5. 메인 화면 구성
st.title("🥗 AI 기반 초개인화 식단 추천 PC 대시보드")
st.caption("머신러닝 대사 분석 엔진 기반 맞춤형 영양 밸런스 & 모니터링 시스템")

# Step 01. Morning Alert
st.info(f"🔔 **Morning Alert** | 오늘의 권장 섭취 칼로리는 **{target_calories:,.0f} kcal** 입니다. ({condition_msg})")

# 상단 핵심 지표 카드 (Output: 맞춤형 진단 결과)
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("BMI / 허리둘레", f"{bmi:.1f} / {waist}cm", "복부비만 주의" if (gender_val==0 and waist>=90) or (gender_val==1 and waist>=85) else "정상 범위", delta_color="inverse")
with col2:
    st.metric("기초대사량 (BMR)", f"{bmr:,.0f} kcal", "최소 에너지 요구량")
with col3:
    st.metric("일일 총소비량 (TDEE)", f"{tdee:,.0f} kcal", f"활동지수 {activity_val}")
with col4:
    st.metric("AI 권장 칼로리 결손", f"-{predicted_deficit:,.0f} kcal", "건강한 지방 감량 목표")

st.divider()

# Step 02 & Step 03 2단 레이아웃
left_col, right_col = st.columns([1.1, 1.2])

with left_col:
    st.subheader("🍽️ Step 02. Smart Diet Menu (탄단지 황금 비율)")
    
    # 탄단지 비율 설정 (50 : 25 : 25)
    carb_kcal = target_calories * 0.50
    prot_kcal = target_calories * 0.25
    fat_kcal = target_calories * 0.25
    
    carb_g = carb_kcal / 4
    prot_g = prot_kcal / 4
    fat_g = fat_kcal / 9
    
    # 도넛 차트 생성
    fig_donut = go.Figure(data=[go.Pie(
        labels=[f"탄수화물 ({carb_g:.0f}g)", f"단백질 ({prot_g:.0f}g)", f"지방 ({fat_g:.0f}g)"],
        values=[50, 25, 25],
        hole=0.55,
        marker_colors=['#4CAF50', '#2196F3', '#FF9800']
    )])
    fig_donut.update_layout(
        height=280,
        margin=dict(t=10, b=10, l=10, r=10),
        annotations=[dict(text=f"{target_calories:,.0f}<br>kcal", x=0.5, y=0.5, font_size=18, showarrow=False)]
    )
    st.plotly_chart(fig_donut, use_container_width=True)
    
    # 칼로리 구간별 맞춤형 식단 데이터
    st.markdown("**📌 오늘의 AI 맞춤 식단 큐레이션**")
    meal_ratio = target_calories / 1800.0
    diet_data = pd.DataFrame({
        "끼니": ["아침 (30%)", "점심 (40%)", "저녁 (30%)"],
        "추천 메뉴": [
            f"현미밥 {int(150*meal_ratio)}g, 닭가슴살 스크램블 에그, 방울토마토",
            f"잡곡밥 {int(180*meal_ratio)}g, 소고기 우둔살 구이 {int(120*meal_ratio)}g, 쌈채소, 된장국",
            f"구운 연어 스테이크 {int(130*meal_ratio)}g, 고구마 {int(120*meal_ratio)}g, 아보카도 샐러드"
        ],
        "칼로리": [
            f"{int(target_calories*0.30)} kcal",
            f"{int(target_calories*0.40)} kcal",
            f"{int(target_calories*0.30)} kcal"
        ]
    })
    st.dataframe(diet_data, hide_index=True, use_container_width=True)

with right_col:
    st.subheader("📊 Step 03. PC Dashboard (체성분 변화 및 관리)")
    
    # 시뮬레이션용 최근 7일 체중 변화 추이 데이터
    dates = pd.date_range(end=pd.Timestamp.today(), periods=7)
    simulated_weights = [round(weight + (6 - i) * 0.25 + np.random.uniform(-0.1, 0.1), 1) for i in range(7)]
    simulated_weights[-1] = weight  # 오늘 체중 반영
    
    trend_df = pd.DataFrame({"날짜": dates.strftime("%m-%d"), "체중(kg)": simulated_weights})
    fig_line = px.line(trend_df, x="날짜", y="체중(kg)", markers=True, title="최근 7일 체중 변화 추이")
    fig_line.update_traces(line_color="#2E7D32", line_width=3, marker_size=8)
    fig_line.update_layout(height=280, margin=dict(t=40, b=10, l=10, r=10))
    st.plotly_chart(fig_line, use_container_width=True)
    
    # 하루 루틴 체크리스트
    st.markdown("**✅ 오늘의 식단 및 루틴 이행 체크**")
    c1, c2 = st.columns(2)
    with c1:
        st.checkbox("아침 식단 기록 완료", value=True)
        st.checkbox("점심 식단 기록 완료", value=False)
    with c2:
        st.checkbox("물 2L 섭취 달성", value=False)
        st.checkbox("저녁 식단 기록 완료", value=False)