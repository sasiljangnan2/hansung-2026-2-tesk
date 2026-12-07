# -*- coding: utf-8 -*-
"""
Created on Tue Nov 14 21:21:10 2023

@author: BigData
"""


#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 8장 컨볼루션 신경망_2 1~10쪽. ImageNet 사전 학습 ResNet50을 그대로 분류기로 사용.
# [실행 흐름] pretrained 모델 → 영상224×224 → 배치축 → 모델 전처리 → predict1000클래스 → Top-5 이름.
# 이 파일은 fit을 호출하지 않는다. rabbit.jpg 한 장을 보고 모델을 학습시키는 코드가 아니다.
#
# [핵심 개념] 전이 학습: 다른 데이터로 학습한 가중치를 목표 과업에 재사용해 데이터·학습 비용을 줄인다.
# 1) 그대로 분류: 사전 학습 모델의 기존 클래스/헤드 그대로 추론. 추가 학습 없음.
# 2) 특징 추출기: 백본 가중치를 고정(trainable=False), 기존 헤드를 제거하고 새 분류기만 학습.
# 3) 미세 조정: 새 분류기와 백본 일부/전체를 작은 학습률로 재학습. 고정한 층과 낮은 학습률은 다른 개념.
# include_top=False는 기존 분류 헤드 제외이지 '백본 학습 금지'가 아니다. 학습 여부는 trainable로 결정.
# 목표 데이터 크기·유사도에 따라 고정 범위를 고른다. 낮은 층은 에지/색, 높은 층은 과업별 추상 특징.
# [백본 비교] VGG: 작은 3×3 커널 반복. GoogLeNet: 여러 크기 분기+1×1 차원 축소인 Inception.
# ResNet: residual/skip connection으로 F(x)+x (차원 다르면 투영). 일반 ResNet을 Inception 구조라 부르지 않는다.
# DenseNet: 앞 층 특징들을 채널 방향으로 이어붙여 재사용. ResNet의 덧셈과 구분한다.
# Top-1은 1위가 정답, Top-5는 상위 5개 중 정답 포함. 확률 값과 순위 인덱스는 다르다.
# [헷갈리는 점] 모델마다 전처리 규칙이 다르다. 무조건 /255나 같은 preprocess_input을 적용하지 않는다.
# OpenCV imread는 BGR, Keras 디렉터리 이미지 로더는 보통 RGB. 학습과 추론의 색 순서를 일치시킨다.
#endregion

import numpy as np
import cv2 as cv
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input, decode_predictions

#%% ResNet50 Model Load

# [모델 의미] weights='imagenet'은 학습된 가중치 사용. 기본 include_top=True이므로 ImageNet1000클래스 헤드 포함.
# 임의의 새 견종120개를 구별하는 모델과는 출력 클래스 정의가 다르다.
model=ResNet50(weights="imagenet")

img=cv.imread("rabbit.jpg")
# [배열 읽기] resize의 인자는(너비,높이), reshape 결과는(배치,높이,너비,채널)=(1,224,224,3).
# 공간 크기를 바꿔도3채널은 유지된다. reshape가 BGR↔RGB 색 변환을 수행하지는 않는다.
x=np.reshape(cv.resize(img, (224,224)),(1, 224,224,3))
# [현재 코드 주의] ResNet50의 이 preprocess_input은 RGB 입력을 가정해 BGR로 바꾸고 채널 평균을 뺀다.
# 그런데 위 imread 결과는 이미 BGR이다. 정확한 적용에는 RGB로 맞춘 뒤 이 함수에 주는 흐름이 필요하다.
# 이 파일의 원래 실행문은 유지했으며 전처리 불일치 가능성을 설명만 붙였다.
x=preprocess_input(x)

preds=model.predict(x) #preds.shape
# [출력 해석] preds=(1,1000), decode_predictions(...,top=5)는 샘플마다(클래스ID,설명,점수) 튜플5개.
# 뒤 [0]은 첫 샘플의 목록 선택. ImageNet1000클래스 출력에 쓰며 임의120클래스 모델에는 맞지 않는다.
top5=decode_predictions(preds, top=5)[0] #return list
print("Prediction", top5)

for i in range(5):
    cv.putText(img, top5[i][1]+':'+str(top5[i][2]),(10, 20+i*20),cv.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255),2)
    
cv.imshow("Result", img)

cv.waitKey()
cv.destroyAllWindows()
         

