# -*- coding: utf-8 -*-
"""
Created on Mon Nov  6 20:41:46 2023

@author: BigData
"""
#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 7장 딥러닝 비전_1 7~18쪽; _2 13~35,40~49쪽. MNIST의 얕은 MLP.
# [빠른 찾기] 순전파·XOR·활성함수·SGD/Adam·가중치 수. 상세 역전파는 ch7_5_DMLP.py.
# [현재 모델] 784→512(tanh)→10(softmax). 매개변수=785*512+513*10=407,050개.
#
# [핵심 개념] 기계학습: 데이터 수집 → 모델 선택 → 가중치 학습 → 새 데이터 추론/성능 평가.
# 회귀는 연속값, 분류는 이산 부류를 예측. 특징 x와 정답/레이블 y(ground truth)를 구분한다.
# 규칙 기반/SIFT는 특징을 사람이 설계하고, CNN은 과업에 유용한 필터를 데이터로 학습한다.
# 뉴런은 z=sum(w[i]*x[i])+b, a=activation(z). b는 결정 경계를 원점 밖으로 옮기는 바이어스.
# 단층 퍼셉트론의 결정 경계는 선형. XOR는 단일 직선으로 분리 못 하므로 비선형 은닉층이 필요하다.
# 활성 함수 없이 선형층만 여러 번 합성하면 결국 하나의 선형(바이어스 포함 시 affine) 변환이다.
# [활성 함수] sigmoid(z)=1/(1+exp(-z)), 도함수 a*(1-a). 양끝 포화 구간에서는 기울기가 작다.
# tanh는 -1~1, 도함수 1-a*a. ReLU(z)=max(0,z), z>0 도함수 1, z<0은 0.
# ReLU는 양수 영역 포화를 줄이지만 항상 음수인 노드는 학습이 멈출 수 있다. Leaky ReLU는 음수쪽 작은 기울기.
# softmax(z)[k]=exp(z[k])/sum(exp(z)); 출력 합=1. 서로 배타적인 다중 부류의 출력층에 사용한다.
# softmax는 확률 벡터, argmax는 그중 가장 큰 값의 '인덱스'. 둘은 같은 반환값이 아니다.
# [계산 공식] Dense 입력 d개, 출력 h개, bias 사용 시 매개변수=(d+1)*h. 샘플 수는 포함하지 않는다.
# Input 층은 입력 형상을 선언하고 학습할 가중치는 없다. Dense의 가중치와 바이어스는 학습 대상.
# 매개변수(parameter)=학습되는 w,b; 하이퍼 매개변수=사용자가 정하는 층/노드 수, 학습률, 배치 크기, epoch 등.
# [학습 흐름] forward(예측) → loss(정답과 비교) → backprop(미분) → optimizer(가중치 변경).
# 경사하강: w_new=w_old-eta*dL/dw. 기울기가 양수면 w 감소, 음수면 w 증가(eta>0).
# 역전파는 연쇄법칙으로 기울기를 계산하는 방법, SGD/Adam은 그 기울기로 가중치를 갱신하는 방법.
# 학습률이 지나치게 크면 진동/발산, 너무 작으면 수렴이 느리다. 낮을수록 항상 좋은 것은 아니다.
# epoch는 훈련 데이터 한 바퀴, batch는 한 번의 갱신에 사용하는 샘플 묶음.
# 60,000장을 batch_size=128로 사용하고 마지막 배치를 버리지 않으면 epoch당 ceil(60000/128)=469회 갱신.
# 검증 데이터는 가중치 갱신에 쓰지 않는다. 여러 설정 선택에 사용한 검증 집합과 최종 테스트 집합은 구분한다.
# 여기서 x_test를 validation_data로 쓰는 것은 강의의 간단한 실습 구성이다.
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
from tensorflow.keras.layers import Dense #, Input
from tensorflow.keras.optimizers import SGD
#%% Data handling
(x_train, y_train), (x_test, y_test)=ds.mnist.load_data()
# [배열 읽기] MNIST/Fashion-MNIST는 28×28 흑백. MLP 입력은 샘플마다 784벡터여서 (N,784)로 펼친다.
# reshape는 원소 순서를 유지하며 모양만 바꾼다. 픽셀 값을 삭제하거나 784차원을 학습해 추출하는 것이 아니다.
x_train=x_train.reshape(60000, 784)
x_test=x_test.reshape(10000, 784)
# [핵심 개념] 0~255 픽셀을 float32의 0~1로 정규화. 정수 상태의 나눗셈/과한 수치 범위를 피한다.
# 학습과 테스트·현장 추론에 같은 전처리를 적용해야 한다.
x_train=x_train.astype(np.float32)/255.0  #0~1 normalization
x_test=x_test.astype(np.float32)/255.0 
# [배열 읽기] 레이블 숫자3 → [0,0,0,1,0,0,0,0,0,0]. 입력 특징의 원핫이 아니라 '정답 클래스'의 원핫.
# 훈련 y는 (60000,10), 테스트 y는 (10000,10). 10차원 출력 확률과 같은 축에서 손실을 계산한다.
y_train=tf.keras.utils.to_categorical(y_train, 10)
y_test=tf.keras.utils.to_categorical(y_test, 10)

#%% ANN model Construction
# [모델 연결] Sequential은 입력에서 출력까지 층을 순서대로 쌓는 구조. 분기/잔차 연결은 Functional API가 적합.
# 첫 Dense의 가중치 행렬은 (784,512), bias=(512,), 두 번째는 (512,10), bias=(10,).
mlp=Sequential()
mlp.add(Dense(units=512, activation="tanh", input_shape=(784,)))
mlp.add(Dense(units=10, activation="softmax"))
#mlp.add(Input(shape=(784,)))
#mlp.add(Dense(units=512, activation="tanh"))
#mlp.add(Dense(units=10, activation="softmax"))

#%% SGD
# [핵심 개념] compile은 학습 규칙 설정이지 학습 실행이 아니다. MSE와 accuracy를 동시에 지정해도 역할은 다르다.
# 아래 fit이 실제로 가중치를 갱신한다. optimizer의 learning_rate와 데이터 픽셀 /255는 다른 개념.
mlp.compile(loss="MSE", optimizer=SGD(learning_rate=0.01), metrics=["accuracy"]) #Learing environment configuration
mlp.fit(x_train, y_train, batch_size=128, epochs=50, validation_data=(x_test, y_test), verbose=0)
res=mlp.evaluate(x_test, y_test, verbose=0) #test_loss, test_accuracy
print("SGD_Acuuracy", res[1]*100)

#%% Adam
from tensorflow.keras.optimizers import Adam
# [현재 코드 주의] 위와 '같은 mlp 객체'를 다시 compile하여 이미 SGD로 학습한 가중치에서 Adam 학습을 이어간다.
# 모델을 새로 만들거나 초기 가중치를 복원하지 않았으므로 두 옵티마이저의 공정한 초기조건 비교는 아니다.
# 서로 다른 모델로 비교하는 예제는 ch7_4_최적화.py. compile을 다시 해도 모델 가중치가 자동 초기화되지 않는다.
mlp.compile(loss="MSE", optimizer=Adam(learning_rate=0.001), metrics=["accuracy"]) #Learing environment configuration
mlp.fit(x_train, y_train, batch_size=128, epochs=50, validation_data=(x_test, y_test), verbose=2)
res=mlp.evaluate(x_test, y_test, verbose=0)
print("ADAM_Acuuracy", res[1]*100)