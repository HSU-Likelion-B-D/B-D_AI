
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

# --- 데이터 모델 정의 ---

# Java에서 받을 후보 객체 하나하나의 feature
class CandidateFeatures(BaseModel):
    sCategory: float
    sMoodStyle: float
    sPromoPlatform: float
    sReputation: float
    sReach: float

# API 요청 본문 모델: 후보 리스트를 포함
class PredictionRequest(BaseModel):
    candidates: List[CandidateFeatures]

# --- FastAPI 앱 설정 ---

app = FastAPI(
    title="B-D Recommendation API",
    description="LightGBM 모델을 사용하여 추천 점수를 예측하는 API",
    version="1.0.0"
)

# --- 모델 로드 ---
# 앱 시작 시 모델을 미리 로드합니다.
try:
    recommender_model = joblib.load('C:/BD_project/B_D_AI/lgbm_recommender.pkl')
    print("추천 모델 'lgbm_recommender.pkl'을 성공적으로 로드했습니다.")
except FileNotFoundError:
    print("경고: 'lgbm_recommender.pkl' 모델 파일을 찾을 수 없습니다. API가 정상적으로 동작하지 않을 수 있습니다.")
    recommender_model = None

# --- API 엔드포인트 정의 ---

@app.get("/")
def read_root():
    return {"message": "B-D Recommendation API에 오신 것을 환영합니다. /docs 로 이동하여 API 문서를 확인하세요."}


@app.post("/predict")
async def predict(request: PredictionRequest):
    """
    후보 리스트의 특성(feature)들을 받아 각 후보의 매칭 점수를 예측합니다.

    - **request**: 각 후보의 5가지 특성 점수(`sCategory`, `sMoodStyle` 등)를 담은 리스트
    - **return**: 각 후보에 대한 예측 점수(`score`) 리스트
    """
    if not recommender_model:
        return {"error": "모델이 로드되지 않았습니다. 서버 로그를 확인하세요."}

    # Java에서 받은 후보들의 feature 리스트를 numpy 배열로 변환
    features_list = [list(c.dict().values()) for c in request.candidates]
    
    if not features_list:
        return {"scores": []}

    # 모델을 사용하여 예측 수행
    scores = recommender_model.predict(features_list)
    
    # 예측 결과를 JSON 형태로 반환
    return {"scores": scores.tolist()}

# 서버 실행 가이드 (터미널에서 직접 실행 시):
# uvicorn main:app --reload
