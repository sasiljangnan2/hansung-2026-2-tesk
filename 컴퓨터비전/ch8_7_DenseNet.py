# -*- coding: utf-8 -*-
"""
Created on Mon Nov 20 10:57:57 2023

@author: BigData
"""

#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 8장 컨볼루션 신경망_2 11~16쪽. DenseNet121로 Stanford Dogs 120견종 미세 분류.
# [실행 흐름] 클래스별 폴더 → train/validation 배치 → 사전학습 백본+새120클래스 헤드 → 학습 → 모델·이름 저장.
# [현재 구현] base_model.trainable=False 설정이 없으므로 백본도 기본 학습 가능. '헤드만 학습' 코드가 아니다.
# 아주 작은 learning_rate=0.000001로 미세 조정하며 200epoch 수행한다. 고정은 trainable=False일 때이다.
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

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dropout, Dense, Rescaling
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.densenet import DenseNet121
from tensorflow.keras.utils import image_dataset_from_directory
import pathlib

#%% Data Loading

data_path=pathlib.Path("D:/CV_2026/Stanford_dogs/images/images") #image file folder directory

# [데이터 개념] 하위 폴더 이름을 클래스 이름으로 사용. 일반적인 정답은 이미지당 정수 클래스 번호이다.
# image_size=(224,224), batch_size16. 한 배치 입력(N,224,224,3), 레이블(N,), 마지막 N은16보다 작을 수 있다.
train_ds=image_dataset_from_directory(data_path, validation_split=0.2, subset="training",
                                       seed=123, image_size=(224, 224), batch_size=16)
# [검증 분할] 같은 경로/validation_split0.2/seed123으로 training80%,validation20%를 같은 기준으로 나눈다.
# 변수명 test_ds라도 subset='validation'이므로 여기서는 검증 집합이다. 별도 독립 테스트와 구분한다.
test_ds=image_dataset_from_directory(data_path, validation_split=0.2, subset="validation",
                                       seed=123, image_size=(224, 224), batch_size=16)
#save folder name to class_name as class name

# [출력 대응] class_names의 인덱스 순서가 출력120노드의 의미. 추론에서도 같은 순서의 목록을 읽어야 한다.
class_names = train_ds.class_names
print(class_names)
#%% Model Construction

# [핵심 개념] include_top=False는1000클래스 헤드 제외. 원래 ImageNet 특징 추출 가중치는 그대로 가져온다.
# 기본224입력에서 백본 출력은 보통7×7×1024. Flatten→50176, Dense1024는 큰 매개변수를 갖는다.
# 전이학습이라도 새 헤드가 너무 크거나 데이터가 적으면 과적합 가능. 미세 조정은 검증곡선으로 판단한다.
base_model=DenseNet121(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
cnn=Sequential()
# [전처리] 이 구현은 모델 안에1/255를 포함한다. 추론 때 모델 밖에서 또 /255하면 이중 정규화가 된다.
# DenseNet 권장 preprocess_input과 단순1/255는 같지 않다. 사전 학습 당시의 전처리 규약도 확인한다.
# 디렉터리 로더는 기본RGB이므로 ch8_8_품종분류.py의 OpenCV BGR 입력과 순서를 맞추는 것이 원칙이다.
cnn.add(Rescaling(1./255.))
cnn.add(base_model)
cnn.add(Flatten())
cnn.add(Dense(1024, activation="relu"))
cnn.add(Dropout(0.75))
cnn.add(Dense(units=120, activation="softmax"))

#%% compile and fit

# [손실 연결] 폴더 로더의 정답은 정수이므로 sparse_categorical_crossentropy. 출력은120개 softmax 확률.
# fit(train_ds)는 이미 배치가 구성된 데이터셋을 받아 로더의 배치16을 사용한다.
cnn.compile(loss="sparse_categorical_crossentropy", optimizer=Adam(learning_rate=0.000001), metrics=["accuracy"])
hist=cnn.fit(train_ds, epochs=200, validation_data=test_ds, verbose=2)

# [현재 코드 주의] evalute는 기존 코드의 철자 오류이다. 실제 메서드 이름은 evaluate.
# 원문 동작을 바꾸지 않고 주석만 추가했으므로 이 줄은 실행 시 AttributeError가 날 수 있다.
print("Accuracy", cnn.evalute(test_ds, verbose=0)[1]*100)

cnn.save("cnn_for_stanford_dogs_26.keras")

#%% save class name  to file
import pickle
f=open("dog_species_names.txt", "wb")
# [저장 개념] 모델 파일은 가중치/구조, 여기 pickle 파일은 출력 인덱스에 대응하는 클래스 이름 목록.
# .txt 확장자라도 wb/pickle.dump로 저장했으므로 일반 텍스트가 아니라 pickle 바이너리이다.
# 추론 시 클래스 목록이 뒤바뀌면 확률 자체가 맞아도 다른 품종 이름을 표시하게 된다.
pickle.dump(train_ds.class_names, f)
f.close()

#%% Dwraw Accuracy and Loss

import matplotlib.pyplot as plt

plt.plot(hist.history["accuracy"]) #default color: cyan
plt.plot(hist.history["val_accuracy"])
plt.title("Accuracy Graph")
plt.xlabel("epocs")
plt.ylabel("Accuracy")
plt.legend(["train", "validation"])
plt.grid()
plt.show()

#%% Loss

plt.plot(hist.history["loss"]) #default color: cyan
plt.plot(hist.history["val_loss"])
plt.title("Loss Graph")
plt.xlabel("epocs")
plt.ylabel("Loss")
plt.legend(["train", "validation"])
plt.grid()
plt.show()

#%%
'''
import matplotlib.pyplot as plt
import numpy as np
for images, labels in train_ds.take(1):
    plt.imshow(images[0].np().astype("uint8"))
    plt.title(f"label={labels[0]}")
    plt.axis("off")
    plt.show()
'''