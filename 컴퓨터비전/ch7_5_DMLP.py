# -*- coding: utf-8 -*-
"""
Created on Tue Nov  7 22:45:22 2023

@author: BigData
"""
#%%
#import os
#os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
#%%
#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 7장 딥러닝 비전_2 53~61,69~77쪽. 깊은 MLP와 교차 엔트로피, 역전파 이론.
# [현재 모델] 784→1024→512→512→10. 은닉 ReLU, 출력 softmax.
# [계산 공식] 매개변수=785*1024+1025*512+513*512+513*10=1,596,426개.
# [빠른 찾기] 연쇄법칙·delta·학습률·loss와accuracy·epoch·과적합. Fashion 과제는 ch7_5_FashionMNIST.py.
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
# [계산 공식] 역전파 손계산용: z^l=W^l*a^(l-1)+b^l, a^l=f(z^l)로 기호를 통일한다.
# 손실 L=(1/2)*sum((a^L-t)**2), 출력이 sigmoid이면 delta^L=(a^L-t)*a^L*(1-a^L).
# 은닉층 delta^l=((W^(l+1)).T @ delta^(l+1)) * f'(z^l). *는 여기서 원소별 곱.
# dL/dW^l=delta^l @ (a^(l-1)).T, dL/db^l=delta^l. 단일 연결은 '도착 노드 delta × 출발 노드 출력'.
# 연쇄법칙: dL/dw=(dL/da)*(da/dz)*(dz/dw). 은닉 노드가 여러 출력에 영향을 주면 경로별 기여를 합산한다.
# 모든 기울기는 같은 순전파에 쓰인 가중치로 계산한 뒤 갱신한다. 먼저 바꾼 출력층 가중치로 은닉 기울기를 구하지 않는다.
# softmax+교차 엔트로피의 출력 로짓 기울기는 (예측 확률-원핫 정답)으로 단순화된다(평균 인자는 별도).
# [헷갈리는 점] 위 delta 식은 sigmoid+1/2 제곱합 가정. ReLU나 다른 loss에 그대로 대입하면 안 된다.
# 7장 2부 71쪽과 72~77쪽은 z,a,y의 정의가 바뀐다. 문제에서 '정답/예측/활성화 전' 역할부터 확인한다.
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
#
# [그래프 해석] train loss 감소 + val loss 증가/악화가 지속되면 과적합 의심: 일반화가 나빠지는 상태.
# 훈련/검증 성능 모두 낮으면 과소적합·학습 부족·전처리/모델 설정 등을 점검한다.
# 학습은 했지만 현장 입력 분포가 다르면 dataset shift. 과적합과 같은 말은 아니다.
# 대응: 적절한 데이터 증강, 드롭아웃, 조기 종료, 모델 용량 조정. 보장된 단일 해결책은 없다.
# History.history['accuracy'/'loss']는 epoch별 훈련 값, 'val_accuracy'/'val_loss'는 검증 값.
# evaluate는 평가 시점의 손실·지표. predict는 예측 출력이며 정답을 입력받지 않는다.
#endregion

import tensorflow as tf
import tensorflow.keras.datasets as ds
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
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
# [핵심 개념] 깊이는 비선형 변환의 합성 횟수와 관련된다. 은닉층3개+출력층1개를 가중치 층4개로 센다.
# 입력 선언 Input은 학습 가중치가 없는 형상 선언. '입력 포함 층수'와 '가중치 층수'를 구분한다.
dmlp=Sequential()
dmlp.add(Input(shape=(784,)))
dmlp.add(Dense(units=1024, activation="relu"))
dmlp.add(Dense(units=512, activation="relu"))
dmlp.add(Dense(units=512, activation="relu"))
dmlp.add(Dense(units=10, activation="softmax"))

#%% Adam
# [손실 연결] 정답을 to_categorical로 원핫 변환했으므로 categorical_crossentropy와 맞는다.
# Adam(0.0001)의 작은 보폭으로 갱신. 출력층이 softmax라 예측은 각 숫자 클래스의 확률이다.
dmlp.compile(loss="categorical_crossentropy", optimizer=Adam(learning_rate=0.0001), 
             metrics=["accuracy"]) #Learing environment configuration
hist=dmlp.fit(x_train, y_train, batch_size=128, epochs=50, 
         validation_data=(x_test, y_test), verbose=2)

print("Acuuracy", dmlp.evaluate(x_test, y_test, verbose=0)[1]*100)

# [학습과 추론] 저장은 학습한 구조·가중치 등을 파일로 보관. load_model한 뒤 predict만 하면 새 학습은 하지 않는다.
# ch7_7_손글씨.py가 읽는 파일 이름은 dmlp_trained_26.keras이므로 실제 저장 파일 이름과 맞는지 따로 확인한다.
dmlp.save("dmlp_trained.keras")

#%% Accuracy
import matplotlib.pyplot as plt

plt.plot(hist.history["accuracy"]) #default color: cyan
plt.plot(hist.history["val_accuracy"])
plt.title("Accuracy Graph")
plt.xlabel("epocs")
plt.ylabel("accuracy")
plt.legend(["train", "test"])
plt.grid()
plt.show()

#%% Loss

plt.plot(hist.history["loss"]) #default color: cyan
plt.plot(hist.history["val_loss"])
plt.title("Loss Graph")
plt.xlabel("epocs")
plt.ylabel("Loss")
plt.legend(["train", "test"])
plt.grid()
plt.show()
#%%
#CIFAR-10 에 대해서 실습해 볼 것 : 프로그램 7-6