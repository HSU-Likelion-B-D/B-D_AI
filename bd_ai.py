
import lightgbm as lgb
import pandas as pd
from sklearn.model_selection import train_test_split
import joblib # 모델 저장을 위해 joblib 사용

def train_model():
    """
    추천 시스템을 위한 LightGBM 모델을 학습하고 저장합니다.
    """
    # --- 1. 데이터 준비 ---
    # TODO: 실제 데이터 경로와 형식에 맞게 수정해야 합니다.
    # is_contacted: 자영업자가 인플루언서에게 제안을 보냈는지 여부 (1: 예, 0: 아니오)
    try:
        # 예시: recommendation_log.csv 파일이 있다고 가정
        data = pd.read_csv('C:/BD_project/B_D_AI/recommendation_log.csv')
    except FileNotFoundError:
        print("'/B_D_AI/recommendation_log.csv' 파일을 찾을 수 없습니다.")
        print("모델 학습을 위해 샘플 데이터를 생성합니다.")
        # 샘플 데이터 생성
        sample_data = {
            'sCategory': [0.8, 0.2, 0.9, 0.5, 0.1],
            'sMoodStyle': [0.7, 0.3, 0.8, 0.6, 0.2],
            'sPromoPlatform': [0.6, 0.4, 0.7, 0.7, 0.3],
            'sReputation': [0.9, 0.5, 0.95, 0.8, 0.4],
            'sReach': [0.4, 0.8, 0.6, 0.9, 0.5],
            'is_contacted': [1, 0, 1, 1, 0]
        }
        data = pd.DataFrame(sample_data)

    # Feature와 Label 정의
    # Java에서 계산한 5가지 점수를 Feature로 사용
    features = ['sCategory', 'sMoodStyle', 'sPromoPlatform', 'sReputation', 'sReach']
    label = 'is_contacted'

    X = data[features]
    y = data[label]

    # 훈련/테스트 데이터 분리
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- 2. LightGBM 모델 학습 ---
    # LightGBM 데이터셋 생성
    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_eval = lgb.Dataset(X_test, y_test, reference=lgb_train)

    # 모델 파라미터 설정 (분류 문제)
    # 랭킹 문제로 접근하려면 'objective': 'lambdarank' 등으로 변경 필요
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'verbose': -1
    }

    print("LightGBM 모델 학습을 시작합니다...")
    model = lgb.train(params,
                      lgb_train,
                      num_boost_round=100,
                      valid_sets=[lgb_eval],
                      callbacks=[lgb.early_stopping(10)])

    # --- 3. 학습된 모델 저장 ---
    print("학습된 모델을 'lgbm_recommender.pkl' 파일로 저장합니다...")
    joblib.dump(model, 'C:/BD_project/B_D_AI/lgbm_recommender.pkl')
    print("모델 저장 완료.")

if __name__ == '__main__':
    train_model()
