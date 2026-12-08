#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 7장 딥러닝 비전_2 67~68쪽 과제. 의류 10클래스 분류, 숫자 MNIST와 영상 크기/클래스 수는 같다.
# [현재 모델] 784→64(ReLU)→32(ReLU)→10(softmax). epoch30, batch128, Adam 학습률0.001.
# [계산 공식] 첫 Dense=785*64=50,240; 두 번째=65*32=2,080; 출력=33*10=330; 합계52,650.
# [빠른 찾기] 원핫·샘플 축·predict/argmax·훈련/검증 곡선. CNN 과제는 ch8_1_FashionMNIST.py.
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
#
# [그래프 해석] train loss 감소 + val loss 증가/악화가 지속되면 과적합 의심: 일반화가 나빠지는 상태.
# 훈련/검증 성능 모두 낮으면 과소적합·학습 부족·전처리/모델 설정 등을 점검한다.
# 학습은 했지만 현장 입력 분포가 다르면 dataset shift. 과적합과 같은 말은 아니다.
# 대응: 적절한 데이터 증강, 드롭아웃, 조기 종료, 모델 용량 조정. 보장된 단일 해결책은 없다.
# History.history['accuracy'/'loss']는 epoch별 훈련 값, 'val_accuracy'/'val_loss'는 검증 값.
# evaluate는 평가 시점의 손실·지표. predict는 예측 출력이며 정답을 입력받지 않는다.
#endregion

from pathlib import Path
import tensorflow as tf
import tensorflow.keras.datasets as ds
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

tf.keras.utils.set_random_seed(7)

#%% 데이터 준비
(x_train, y_train), (x_test, y_test)=ds.fashion_mnist.load_data()
# [코드 연결] 원핫 변환 전 정수 레이블을 별도로 보관하여 사진의 클래스 이름을 찾는 데 사용한다.
# class_names[labels[i]]는 정답, model.predict 후 argmax는 모델의 예측. 서로 다른 값일 수 있다.
labels=y_train.copy()
class_names=['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
             'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# [배열 읽기] MNIST/Fashion-MNIST는 28×28 흑백. MLP 입력은 샘플마다 784벡터여서 (N,784)로 펼친다.
# reshape는 원소 순서를 유지하며 모양만 바꾼다. 픽셀 값을 삭제하거나 784차원을 학습해 추출하는 것이 아니다.
x_train=x_train.reshape(60000, 784)
x_test=x_test.reshape(10000, 784)
# [핵심 개념] 0~255 픽셀을 float32의 0~1로 정규화. 정수 상태의 나눗셈/과한 수치 범위를 피한다.
# 학습과 테스트·현장 추론에 같은 전처리를 적용해야 한다.
x_train=x_train.astype(np.float32)/255.0
x_test=x_test.astype(np.float32)/255.0
# [배열 읽기] 레이블 숫자3 → [0,0,0,1,0,0,0,0,0,0]. 입력 특징의 원핫이 아니라 '정답 클래스'의 원핫.
# 훈련 y는 (60000,10), 테스트 y는 (10000,10). 10차원 출력 확률과 같은 축에서 손실을 계산한다.
y_train=tf.keras.utils.to_categorical(y_train, 10)
y_test=tf.keras.utils.to_categorical(y_test, 10)

#%% 은닉층 64개, 32개로 모델 구성
dmlp=Sequential()
dmlp.add(Input(shape=(784,)))
dmlp.add(Dense(units=64, activation='relu'))
dmlp.add(Dense(units=32, activation='relu'))
dmlp.add(Dense(units=10, activation='softmax'))

#%% 학습
dmlp.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.001),
             metrics=['accuracy'])
hist=dmlp.fit(x_train, y_train, batch_size=128, epochs=30,
              validation_data=(x_test, y_test), verbose=2)

#%% 훈련 데이터와 검증 데이터의 성능
train_res=dmlp.evaluate(x_train, y_train, verbose=0)
val_res=dmlp.evaluate(x_test, y_test, verbose=0)
print('Train loss:', train_res[0], 'accuracy:', train_res[1])
print('Validation loss:', val_res[0], 'accuracy:', val_res[1])

#%% 첫 5장의 정답과 첫 번째 영상의 클래스별 확률
print('정답 번호:', labels[:5])
print('클래스 이름:', [class_names[i] for i in labels[:5]])
# [배열 읽기] x_train[0]은 (784,), x_train[0:1]은 샘플 축이 남은 (1,784).
# predict 결과 (1,10)에서 [0]을 취하면 첫 샘플의 (10,) 확률 벡터가 된다. [0]이 클래스0만 뜻하지 않는다.
# res 합은 부동소수 오차 범위에서1. np.argmax(res)는 0~9 예측 클래스 번호.
res=dmlp.predict(x_train[0:1], verbose=0)[0]
print('x_train[0]의 클래스별 확률')
for name, probability in zip(class_names,res):
    print(f'{name}: {probability:.8f} ({probability*100:.4f}%)')
print('예측 클래스:', class_names[np.argmax(res)])

dmlp.save(str(Path(__file__).with_name('fashion_mnist_trained.keras')))

#%% 정확도 그래프
plt.figure()
plt.plot(hist.history['accuracy'])
plt.plot(hist.history['val_accuracy'])
plt.title('Accuracy Graph')
plt.xlabel('epochs')
plt.ylabel('accuracy')
plt.legend(['train', 'validation'])
plt.grid()

#%% 손실 그래프
plt.figure()
plt.plot(hist.history['loss'])
plt.plot(hist.history['val_loss'])
plt.title('Loss Graph')
plt.xlabel('epochs')
plt.ylabel('loss')
plt.legend(['train', 'validation'])
plt.grid()

#%% 첫 5장의 영상과 클래스 이름
plt.figure(figsize=(12,3))
for i in range(5):
    plt.subplot(1,5,i+1)
    # [시각화] 정규화·flatten된 입력을 표시할 때만 28×28로 되돌린다. 모델 학습 가중치를 바꾸는 작업이 아니다.
    plt.imshow(x_train[i].reshape(28,28), cmap='gray')
    plt.title(f'{labels[i]}: {class_names[labels[i]]}')
    plt.xticks([]); plt.yticks([])
plt.tight_layout()
plt.show()
