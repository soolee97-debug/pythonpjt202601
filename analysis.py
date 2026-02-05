import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import os


try:
    # 1. 데이터 로드 (데이터 주소 지정)
    git 
    print("--- [데이터 로드 성공] ---")
    
    # 2. 특징(X)과 정답(y) 분리
    X = df.drop('Sales', axis=1)
    y = df['Sales']

    # 3. 데이터 분할 (학습용 80%, 검증용 20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. 인공지능 모델 생성 및 학습
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 5. 결과 도출 및 출력
    predictions = model.predict(X_test)
    r2 = r2_score(y_test, predictions)
    
    print(f"1. AI의 분석 정확도 (R2 Score): {r2:.4f}")
    
    # 영향력 순위 계산
    importances = pd.Series(model.feature_importances_, index=X.columns)
    print(f"2. 광고 매체별 영향력 순위:\n{importances.sort_values(ascending=False)}")
    print("--- [집행 완료] ---")

except FileNotFoundError:
    print("에러: 'data' 폴더 안에 'advertising.csv' 파일이 있는지 확인해 주세요.")
except Exception as e:
    print(f"실행 중 오류 발생: {e}")
    
if not os.path.exists('outputs'):
    os.makedirs('outputs') # outputs 폴더가 없으면 스스로 만듭니다.

    # 결과를 파일로 기록 (Reposit)
with open('outputs/analysis_result.txt', 'w', encoding='utf-8') as f:
    f.write("--- [광고 효율 분석 최종 리포트] ---\n")
    f.write(f"1. AI 분석 정확도 (R2): {r2:.4f}\n\n")
    f.write("2. 매체별 중요도(영향력):\n")
    f.write(importances.to_string())
    f.write("\n\n--- [집행 완료] ---")

print("--- [완료] 결과가 'outputs/analysis_result.txt'에 영구 저장되었습니다. ---")