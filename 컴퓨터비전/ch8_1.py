# -*- coding: utf-8 -*-
"""
Created on Mon Nov 13 12:16:19 2023

@author: BigData
"""

#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 8장 컨볼루션 신경망_1 11~29쪽. LeNet-5를 본뜬 MNIST CNN.
# [현재 구조/출력: 샘플 축 생략]
# 입력28×28×1 → Conv5 same,6개:28×28×6 → Pool2:14×14×6
# → Conv5 valid,16개:10×10×16 → Pool2:5×5×16 → Conv5 valid,120개:1×1×120
# → Flatten120 → Dense84 → Dense10. C-P-C-P-C-FC-FC 구조.
# [계산 공식] 층별 매개변수156,2416,48120,10164,850 → 합계61,706. Pool/Flatten/Input은0.
# 이 숫자는 아래 구현처럼 두 번째 Conv도 전체 입력 채널을 연결한 구조의 값이다.
#
# [핵심 개념] CNN은 지역 수용장(부분 연결)과 가중치 공유로 영상의 공간 구조를 활용하고 필터를 학습한다.
# MLP로 flatten해도 픽셀 숫자 자체가 없어지지는 않지만 2D 이웃 관계를 구조적으로 이용하지 못한다.
# 컨볼루션 앞부분은 특징 추출, 뒷부분은 분류. 역전파로 특징 추출기와 분류기를 함께 학습(end-to-end).
# [계산 공식] dilation=1, 양쪽 패딩 폭 P, 보폭 S, 커널 K이면 한 축 출력=floor((N+2P-K)/S)+1.
# same은 S=1일 때 입력 크기 유지; S>1이면 보통 ceil(N/S). valid는 P=0으로 경계 패딩 없음.
# zero padding은 '값 0으로 패딩'이지 '패딩 폭 P=0'이 아니다. 예: 5×5, K=3,P=1,S=2 → 3×3.
# 필터 모양=(Kh,Kw,Cin), 필터 개수=Cout, 출력 모양=(Hout,Wout,Cout).
# Conv2D 매개변수=(Kh*Kw*Cin+1)*Cout (일반 합성곱, bias 사용). +1은 필터당 바이어스 하나.
# 예: 3×3×3 필터 2개는 (27+1)*2=56개. 출력 위치마다 필터를 새로 학습하지 않는다.
# 연산량은 출력 위치 수까지 곱하지만 매개변수 수는 곱하지 않는다. bias 덧셈과 곱셈도 구분한다.
# 실제 DL 라이브러리의 Conv2D는 보통 커널을 뒤집지 않는 상관 연산으로 구현하지만 관례상 합성곱이라 부른다.
# [풀링] MaxPooling은 각 창 최댓값, AveragePooling은 평균. 공간 크기 축소, 채널 수 유지, 학습 가중치=0.
# 2×2/stride2/valid 풀링의 출력은 floor((N-2)/2)+1. 홀수 입력은 단순 반올림이 아니다.
# Flatten은 샘플 축을 유지하고 H*W*C를 한 축으로 펼침. 학습 가중치=0, 원소 수 유지.
# Dense 입력 d→h 노드의 매개변수=(d+1)*h. flatten 직후 FC에서 매개변수가 급증할 수 있다.
# [헷갈리는 점] 배치 크기는 가중치 수에 포함하지 않는다. Keras 기본 배열은 (N,H,W,C), Input은 (H,W,C).
# 풀링은 작은 위치 변화에 둔감하게 하지만 모든 이동·회전에 완전히 불변으로 만들지는 않는다.
# SIFT의 고정 설계 특징과 달리 CNN 커널은 손실을 줄이도록 학습된다.
#
# [손실 함수] MSE=mean((prediction-target)**2). 평균을 샘플/부류 중 어느 축에 내는지 문제 정의를 확인한다.
# PPT 8장 1부 48쪽의 0.22는 5부류 오차제곱의 합(SSE); 부류 평균은 0.22/5=0.044이다.
# 교차 엔트로피 CE=-sum(t[k]*log(p[k])). 원핫 정답이면 CE=-log(정답 클래스의 확률).
# 예: 정답 확률 0.6이면 -ln(0.6)≈0.5108, 0.2이면 -ln(0.2)≈1.6094. 크게 틀릴수록 손실 증가.
# 원핫 레이블 (N,C) ↔ categorical_crossentropy, 정수 레이블 (N,) 또는 (N,1) ↔ sparse_categorical_crossentropy.
# 두 손실은 같은 정답 정보를 다른 표현으로 받는다. sparse가 '클래스가 적음'을 뜻하지 않는다.
# loss는 학습 목표, accuracy는 최댓값 부류와 정답의 일치 비율. accuracy가 같아도 loss는 다를 수 있다.
# Focal loss=-(1-p_t)**gamma*log(p_t): 쉬운 샘플(p_t 큼) 비중을 낮춰 불균형 상황의 어려운 샘플에 집중.
# gamma=0이면 CE. p_t는 정답에 부여한 확률이다. RetinaNet은 원래 객체 검출 논문이다.
# [옵티마이저] SGD는 현재 기울기로 갱신. Momentum은 이전 이동 방향을 누적해 진동을 줄인다.
# AdaGrad는 제곱기울기 누적으로 가중치별 보폭 조정; 누적량이 커지면 보폭이 작아진다.
# RMSprop은 제곱기울기를 지수이동평균으로 누적. Adam은 1차·2차 모멘트와 편향 보정을 사용한다.
# Adam을 '모멘텀+적응 보폭'으로 기억할 수 있지만 항상 SGD보다 좋은 것은 아니다.
#endregion

import tensorflow as tf
import tensorflow.keras.datasets as ds
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dropout, Dense, Input
from tensorflow.keras.optimizers import Adam
#%% Data handling
(x_train, y_train), (x_test, y_test)=ds.mnist.load_data()
# [배열 읽기] 흑백 영상도 채널 축1을 명시하여 (60000,28,28,1)로 만든다. MLP의 (60000,784)와 구분.
# Input(shape=(28,28,1))에는 batch 축을 넣지 않는다. batch_size128은 fit에서 한 번에 처리할 샘플 수.
x_train=x_train.reshape(60000, 28, 28, 1)
x_test=x_test.reshape(10000, 28, 28, 1)
x_train=x_train.astype(np.float32)/255.0  #0~1 normalization
x_test=x_test.astype(np.float32)/255.0 
# [정답 표현] 클래스 번호를10차원 원핫으로 바꾸므로 categorical_crossentropy를 사용한다.
# 이미지를 원핫으로 바꾸는 것이 아니며, CNN 입력 모양은 여전히 (N,H,W,C)이다.
y_train=tf.keras.utils.to_categorical(y_train, 10)
y_test=tf.keras.utils.to_categorical(y_test, 10)

#%% CNN Modeling
cnn=Sequential()
cnn.add(Input(shape=(28,28,1)))
# [계산 예] 입력 채널1,5×5필터6개 → (25*1+1)*6=156. same,stride1이므로 공간28×28 유지.
cnn.add(Conv2D(6, (5,5), padding='same', activation="relu"))#padding='same: padding
cnn.add(MaxPooling2D(pool_size=(2,2), strides=2))
# [계산 예] 입력14×14×6에5×5×6필터16개,valid → (14-5)+1=10, 매개변수(150+1)*16=2416.
cnn.add(Conv2D(16, (5,5), padding='valid',activation='relu')) #padding=valid: no padding
cnn.add(MaxPooling2D(pool_size=(2,2), strides=2))
# [계산 예] 5×5×16에5×5×16필터120개 → 1×1×120, 매개변수(400+1)*120=48,120.
cnn.add(Conv2D(120, (5,5), padding='valid',activation='relu'))
# [핵심 개념] 앞 단계의 공간·채널 축을 한 벡터로 펼친다. 픽셀값 학습/가중치 추가 없이 형상만 변경.
# 이 벡터 길이가 다음 Dense의 입력 d이므로 Dense 매개변수=(d+1)*노드 수로 계산한다.
cnn.add(Flatten())
cnn.add(Dense(units=84, activation="relu"))
cnn.add(Dense(units=10, activation="softmax"))

cnn.compile(loss="categorical_crossentropy", optimizer=Adam(learning_rate=0.001), metrics=["accuracy"])
cnn.fit(x_train, y_train, batch_size=128, epochs=30, validation_data=(x_test, y_test), verbose=2)

res=cnn.evaluate(x_test, y_test, verbose=0)
print("======================================")
print("Accuracy", res[1]*100)

