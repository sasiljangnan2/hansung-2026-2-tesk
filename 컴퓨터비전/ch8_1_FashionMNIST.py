#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 8장 컨볼루션 신경망_2 22쪽 과제; _1 11~24쪽 계산 이론.
# [현재 구조/출력: 샘플 축 생략]
# 28×28×1 → Conv3 same64:28×28×64 → Pool2:14×14×64
# → Conv3 valid32:12×12×32 → Pool2:6×6×32 → Flatten1152 → Dense100 → Dense10.
# [계산 공식] Conv1=(9*1+1)*64=640, Conv2=(9*64+1)*32=18,464.
# Dense100=(1152+1)*100=115,300, 출력=(100+1)*10=1,010. 전체135,414개.
# MLP 과제52,650개와 비교하되 CNN이 모든 구성에서 항상 매개변수가 더 적다는 뜻은 아니다.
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
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from tensorflow.keras.optimizers import Adam

tf.keras.utils.set_random_seed(7)

#%% 데이터 준비
(x_train, y_train), (x_test, y_test)=ds.fashion_mnist.load_data()
# [코드 연결] 원핫 변환 이전의 정수 정답을 보관. labels[5:10]은 인덱스5,6,7,8,9 다섯 장의 정답.
labels=y_train.copy()
class_names=['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
             'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# [배열 읽기] 흑백 영상도 채널 축1을 명시하여 (60000,28,28,1)로 만든다. MLP의 (60000,784)와 구분.
# Input(shape=(28,28,1))에는 batch 축을 넣지 않는다. batch_size128은 fit에서 한 번에 처리할 샘플 수.
x_train=x_train.reshape(60000, 28, 28, 1)
x_test=x_test.reshape(10000, 28, 28, 1)
x_train=x_train.astype(np.float32)/255.0
x_test=x_test.astype(np.float32)/255.0
# [정답 표현] 클래스 번호를10차원 원핫으로 바꾸므로 categorical_crossentropy를 사용한다.
# 이미지를 원핫으로 바꾸는 것이 아니며, CNN 입력 모양은 여전히 (N,H,W,C)이다.
y_train=tf.keras.utils.to_categorical(y_train, 10)
y_test=tf.keras.utils.to_categorical(y_test, 10)

#%% CNN 모델 구성
cnn=Sequential()
cnn.add(Input(shape=(28,28,1)))
cnn.add(Conv2D(64, (3,3), strides=1, padding='same', activation='relu'))
cnn.add(MaxPooling2D(pool_size=(2,2), strides=2))
cnn.add(Conv2D(32, (3,3), strides=1, padding='valid', activation='relu'))
cnn.add(MaxPooling2D(pool_size=(2,2), strides=2))
# [핵심 개념] 앞 단계의 공간·채널 축을 한 벡터로 펼친다. 픽셀값 학습/가중치 추가 없이 형상만 변경.
# 이 벡터 길이가 다음 Dense의 입력 d이므로 Dense 매개변수=(d+1)*노드 수로 계산한다.
cnn.add(Flatten())
cnn.add(Dense(units=100, activation='relu'))
cnn.add(Dense(units=10, activation='softmax'))

#%% 학습
cnn.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.001),
            metrics=['accuracy'])
hist=cnn.fit(x_train, y_train, batch_size=128, epochs=30,
             validation_data=(x_test, y_test), verbose=2)

#%% 훈련 데이터와 검증 데이터의 성능
train_res=cnn.evaluate(x_train, y_train, verbose=0)
val_res=cnn.evaluate(x_test, y_test, verbose=0)
print('Train loss:', train_res[0], 'accuracy:', train_res[1])
print('Validation loss:', val_res[0], 'accuracy:', val_res[1])

#%% 5~9번 영상의 정답과 5번 영상의 클래스별 확률
print('정답 번호:', labels[5:10])
print('클래스 이름:', [class_names[i] for i in labels[5:10]])
# [배열 읽기] x_train[5]는 (28,28,1), x_train[5:6]은 샘플축을 유지한 (1,28,28,1).
# predict 결과 (1,10)에서 [0]을 취하면 한 장의10클래스 확률. np.argmax(res)가 예측 클래스 번호.
res=cnn.predict(x_train[5:6], verbose=0)[0]
print('x_train[5]의 클래스별 확률')
for name, probability in zip(class_names,res):
    print(f'{name}: {probability:.6f} ({probability*100:.4f}%)')
pred_class=np.argmax(res)
print('예측 클래스 번호:', pred_class)
print('예측 클래스 이름:', class_names[pred_class])

cnn.save(str(Path(__file__).with_name('fashion_mnist_cnn_trained.keras')))

#%% 정확도 그래프
plt.figure()
# [그래프 읽기] x축을1~30으로 명시하여 epoch 번호를 표시한다. hist의 각 값도30개여야 길이가 맞는다.
# 훈련과 검증 곡선의 간격·추세를 함께 보고 일반화 성능을 판단한다.
plt.plot(range(1,31), hist.history['accuracy'])
plt.plot(range(1,31), hist.history['val_accuracy'])
plt.title('Accuracy Graph')
plt.xlabel('epochs')
plt.ylabel('accuracy')
plt.legend(['train', 'validation'])
plt.grid()

#%% 손실 그래프
plt.figure()
plt.plot(range(1,31), hist.history['loss'])
plt.plot(range(1,31), hist.history['val_loss'])
plt.title('Loss Graph')
plt.xlabel('epochs')
plt.ylabel('loss')
plt.legend(['train', 'validation'])
plt.grid()

#%% 5~9번 영상과 클래스 이름
plt.figure(figsize=(12,3))
for i in range(5,10):
    plt.subplot(1,5,i-4)
    plt.imshow(x_train[i].reshape(28,28), cmap='gray')
    plt.title(f'{labels[i]}: {class_names[labels[i]]}')
    plt.xticks([]); plt.yticks([])
plt.tight_layout()
plt.show()
