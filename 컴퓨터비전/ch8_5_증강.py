# -*- coding: utf-8 -*-
"""
Created on Tue Nov 14 20:44:12 2023

@author: BigData
"""

#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 8장 컨볼루션 신경망_1 53~58쪽. 데이터 증강 결과를 시각화하는 예제.
# [실행 흐름] CIFAR-10 일부15장 → 변형 규칙 → 배치 생성기 → next로 증강본 확인.
# [핵심 개념] 온라인 증강은 배치를 꺼낼 때 랜덤 변형하며 원본 파일을 계속 새로 저장하는 방식이 아니다.
# 증강은 학습 가능한 특징의 다양성을 늘리는 규제이다. 새로운 정답 정보를 저절로 생성하는 것은 아니다.
# 일반 분류에서는 변형 후에도 원래 레이블을 유지해야 한다. 6/9 회전처럼 의미가 바뀌는 변형은 주의.
# 검출/분할 과업이면 영상 변형과 박스/마스크 정답의 좌표 변형을 함께 해야 한다.
# 오프라인 증강은 변형본을 미리 파일 등으로 저장하는 방식. 온라인과 구분한다.
#
# [핵심 개념] 규제는 훈련 샘플 암기를 줄이고 새 데이터의 일반화 성능을 높이기 위한 제약/학습 전략.
# Dropout(p)는 훈련 중 활성값 일부를 비율 p로 0으로 만든다. 가중치를 영구히 삭제하는 연산이 아니다.
# 훈련에서는 매번 다른 마스크, 일반적인 evaluate/predict에서는 끔. 그래서 train/val 곡선 비교에도 영향.
# Keras의 inverted dropout은 살아남은 값을 1/(1-p)로 조절한다. 가중치 개수는 줄지 않는다.
# 합성곱은 가중치를 여러 위치가 공유하므로 한 위치가 drop되어도 같은 커널이 다른 위치에서 갱신될 수 있다.
# 따라서 'drop한 위치의 관련 가중치는 언제나 전부 업데이트 안 됨'으로 일반화하면 안 된다.
# 데이터 증강: 원래 레이블을 유지하는 범위의 회전·이동·반전 등을 적용. 과업 의미를 깨는 변형은 피한다.
# 조기 종료는 보통 검증 손실 등을 모니터링해 개선이 멈추면 중단한다. 현재 코드에 자동 적용된 것은 아니다.
#endregion

import tensorflow.keras.datasets as ds
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

#%%
(x_train, y_train), (x_test, y_test)=ds.cifar10.load_data()
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)

x_train=x_train.astype("float32")/255.0  #0~1 normalization
x_train=x_train[0:15]; y_train=y_train[0:15]

class_names=["airplane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

plt.figure(figsize=(20,2))
plt.suptitle("First 15 images in train set")

for i in range(15):
    plt.subplot(1,15,i+1)
    plt.imshow(x_train[i])
    plt.xticks([]); plt.xticks([])
    plt.title(class_names[int(y_train[i])])
    
plt.show()

#%% Data Generation

batch_siz=4
# [인자 해석] rotation_range20은 대략-20~20도 랜덤 회전. width/height_shift_range0.2는 해당 축 크기20%까지 이동.
# horizontal_flip=True는 좌우 반전을 랜덤 허용한다. 반전된 자동차도 자동차라는 레이블이 유지된다.
generator=ImageDataGenerator(rotation_range=20.0, width_shift_range=0.2,
                             height_shift_range=0.2, horizontal_flip=True)
# [배열 읽기] flow는 (영상배치,정답배치)를 순서대로 제공하는 반복자. 배치4면 보통 (4,32,32,3)과(4,1).
# 15장은4,4,4,3으로 나뉠 수 있으므로 마지막 배치는 항상4라고 가정할 수 없다.
# 이 코드는 처음3번 next만 꺼내므로 보통4장씩 표시한다. 일반 반복에서는 len(img)를 확인하는 게 맞다.
gen=generator.flow(x_train, y_train, batch_size=batch_siz)

for a in range(3):
    # [현재 코드] 여기서는 증강 결과를 그려볼 뿐 모델.fit을 호출하지 않아 학습이 일어나지 않는다.
    # 데이터 생성기를 학습에 넣어야 증강된 입력으로 가중치가 업데이트된다.
    img, label=next(gen) #생성된 (X,y) data 반환
    plt.figure(figsize=(8, 2.4))
    plt.suptitle("Generator trial" + str(a+1))
    for i in range(batch_siz):
        plt.subplot(1, batch_siz, i+1)
        plt.imshow(img[i])
        plt.xticks([]); plt.xticks([])
        plt.title(class_names[int(label[i])])
    plt.show()


