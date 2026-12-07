#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 7장 딥러닝 비전_2 62~66쪽. 우편번호 인식기 v.1: 깊은 MLP 추론.
# [실행 흐름] 모델 읽기 → 숫자5칸 입력 → ROI → 28×28/반전 → (5,784)/정규화 → predict → argmax.
# [빠른 찾기] 데이터셋 시프트·배치 축·axis=1. CNN 버전은 ch8_4_keras.py.
#
# [핵심 개념] 학습 완료 모델의 추론(inference) 예제. load_model/predict만으로 모델 가중치는 학습되지 않는다.
# 훈련 전처리와 추론 전처리의 모양·색·밝기 범위를 맞춰야 한다. 입력 영역 바깥 테두리는 배제한다.
# 배경 흰색/획 검정인 화면을 255-영상으로 뒤집어 MNIST의 배경 검정/획 밝음과 유사하게 만든다.
# MNIST 손글씨와 마우스로 쓴 숫자의 분포가 달라 생기는 성능 저하는 dataset shift의 예이다.
# MNIST 테스트 정확도가 높아도 마우스 입력까지 같은 정확도가 보장되지는 않는다.
# [배열 읽기] 클래스10개, 숫자5개면 predict 출력 (5,10). argmax(axis=1) → 숫자마다 한 개씩 (5,).
# axis=0이면 다섯 샘플 중 열별 최대 위치를 찾아 (10,)이 되어 목적과 다르다.
# argsort는 정렬 인덱스 전체, argmax는 최댓값 인덱스 하나. 확률값 자체는 res에서 인덱싱한다.
# 마우스 callback은 이벤트 발생 시 호출. waitKey는 키 입력과 OpenCV 창 이벤트 처리에 필요하다.
#endregion

import numpy as np
import tensorflow as tf
import cv2 as cv 
import matplotlib.pyplot as plt
import winsound
#%%

model=tf.keras.models.load_model('dmlp_trained_26.keras')
#%%
def reset():
    global img
       
    img=np.ones((200,520,3),dtype=np.uint8)*255
    for i in range(5):
        cv.rectangle(img,(10+i*100,50),(10+(i+1)*100,150),(0,0,255))
    cv.putText(img,'e:erase s:show r:recognition q:quit',(10,40),cv.FONT_HERSHEY_SIMPLEX,0.8,(255,0,0),1)

def grab_numerals():
    numerals=[]
    for i in range(5):
        # [코드 연결] img[y시작:y끝,x시작:x끝,0]으로 각 칸 내부를 자른다. 채널0은 BGR의 Blue이다.
        # 여기 흑백 획/배경에서는 각 채널이 같지만 일반 컬러 영상의 grayscale 변환과는 다른 처리다.
        roi=img[51:149,11+i*100:9+(i+1)*100,0]
        # [전처리] 28×28 resize 후 밝기 반전. 실제 모델에 넣기 전 float32/255로 훈련과 같은 범위를 만든다.
        roi=255-cv.resize(roi,(28,28),interpolation=cv.INTER_CUBIC)
        numerals.append(roi)  
    numerals=np.array(numerals)
    return numerals

def show():
    numerals=grab_numerals()
    plt.figure(figsize=(25,5))
    for i in range(5):
        plt.subplot(1,5,i+1)
        plt.imshow(numerals[i],cmap='gray')
        plt.xticks([]); plt.yticks([])
    plt.show()
    
def recognition():
    numerals=grab_numerals()
    # [MLP 입력] 다섯 장의 (28,28)을 (5,784)로 펼친다. CNN 버전은 채널 축까지 남겨 (5,28,28,1).
    numerals=numerals.reshape(5,784)
    numerals=numerals.astype(np.float32)/255.0
    res=model.predict(numerals) # 신경망 모델로 예측
    # [출력 해석] res[i]는 i번째 숫자의10클래스 확률. axis=1은 각 숫자별 최대확률 클래스 선택이다.
    # 학습을 다시 시키는 것이 아니라 이미 학습한 모델의 출력에서 답을 읽는 과정이다.
    class_id=np.argmax(res,axis=1)
    for i in range(5):
        cv.putText(img,str(class_id[i]),(50+i*100,180),cv.FONT_HERSHEY_SIMPLEX,1,(255,0,0),1)
    winsound.Beep(1000,500)    
        
BrushSiz=4
LColor=(0,0,0)

def writing(event,x,y,flags,param):
    if event==cv.EVENT_LBUTTONDOWN:
        cv.circle(img,(x,y),BrushSiz,LColor,-1) 
    elif event==cv.EVENT_MOUSEMOVE and flags==cv.EVENT_FLAG_LBUTTON: 
        cv.circle(img,(x,y),BrushSiz,LColor,-1)
#%%
reset()
cv.namedWindow('Writing')
cv.setMouseCallback('Writing',writing)

while(True):
    cv.imshow('Writing',img)
    key=cv.waitKey(1)
    if key==ord('e'):
        reset()
    elif key==ord('s'):
        show()        
    elif key==ord('r'):
        recognition()
    elif key==ord('q'):
        break
    
cv.destroyAllWindows()

#%%
winsound.Beep(523, 300)  # 도
winsound.Beep(587, 300)  # 레
winsound.Beep(659, 300)  # 미
