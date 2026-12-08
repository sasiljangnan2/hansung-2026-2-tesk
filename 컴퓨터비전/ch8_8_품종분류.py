#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 8장 컨볼루션 신경망_2 19~21쪽. 견종 인식 GUI: 저장한 모델을 읽고 새 사진에서 추론.
# [실행 흐름] 모델+클래스목록 로드 → Qt 창/버튼 → 사진 읽기 →224배치 → predict120확률 →Top-5 표시.
# [관련 예제] 학습은 ch8_7_DenseNet.py. 여기서 버튼을 눌러 predict해도 모델 가중치가 학습되는 것은 아니다.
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

import cv2 as cv 
import numpy as np
import tensorflow as tf
#import winsound       
import pickle
import sys
from PyQt5.QtWidgets import *

#%% Load model and class name
# [현재 코드 주의] 이 파일은 cnn_for_stanford_dogs.keras를 읽고 ch8_7_DenseNet.py는 ..._26.keras를 저장한다.
# 이름이 다르므로 실제로 어떤 학습 모델을 읽는지 확인해야 한다. 주석 작업에서는 파일 이름을 바꾸지 않았다.
cnn=tf.keras.models.load_model('cnn_for_stanford_dogs.keras')	# 모델 읽기
# [출력 대응] dog_species[i]는 모델의i번째 출력 노드에 대응해야 한다. 이름 목록을 새로 정렬하면 안 된다.
dog_species=pickle.load(open('dog_species_names.txt','rb'))	# 견종 이름
         
#%% make Class and Callback Function
class DogSpeciesRecognition(QMainWindow):
    def __init__(self) :
        # [GUI 개념] 부모 QMainWindow의 초기화. self는 이 창 객체이며 다른 callback도 self.img를 공유한다.
        # 버튼.clicked.connect(함수)는 지금 즉시 실행하는 것이 아니라 클릭 시 호출할 callback을 등록한다.
        super().__init__()
        self.setWindowTitle('견종 인식')
        self.setGeometry(200,200,700,100)
       
        fileButton=QPushButton('강아지 사진 열기',self) 
        recognitionButton=QPushButton('품종 인식',self)
        quitButton=QPushButton('나가기',self) 
        
        fileButton.setGeometry(10,10,100,30)
        recognitionButton.setGeometry(110,10,100,30)
        quitButton.setGeometry(510,10,100,30)
        
        fileButton.clicked.connect(self.pictureOpenFunction)
        recognitionButton.clicked.connect(self.recognitionFunction)                         
        quitButton.clicked.connect(self.quitFunction)
        
    def pictureOpenFunction(self):
        fname=QFileDialog.getOpenFileName(self,'강아지 사진 읽기','./')
        self.img=cv.imread(fname[0])           
        if self.img is None:
            sys.exit("No File")
        cv.imshow("Dog Image", self.img)
        
    def recognitionFunction(self):
        # [입력 모양] 한 장224×224×3 → (1,224,224,3). 모델에 Rescaling이 있으면 여기서 추가 /255하지 않는다.
        # 현재 self.img는 imread의BGR, 학습 로더는RGB이므로 색 순서 불일치 가능성을 주의한다.
        x=np.reshape(cv.resize(self.img, (224, 224)), (1, 224, 224, 3))
        res=cnn.predict(x)[0] #probabilities of 120 classes
        #print(res)
        # [계산 예] res=[0.1,0.7,0.2]라면 argsort(-res)=[1,2,0]. 확률 큰 순서의 '인덱스'이다.
        # res[top5[i]]가 확률, dog_species[top5[i]]가 이름. 가장 높은 확률은 정답 보장이 아니라 모델의 선택이다.
        top5=np.argsort(-res)[0:5] #ascending  sort => -res: decending of absoute value
        #print("-----------")
        #print("top5", top5)
        top5_dog_species_names=[dog_species[i] for i in top5]
        for i in range(5):
            prob='('+str(res[top5[i]])+')'
            name=str(top5_dog_species_names[i]).split('-')[1]
            cv.putText(self.img, prob+name, (10, 100+i*30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255),2)
        cv.imshow("Dog Image", self.img)
        
    def quitFunction(self):
        cv.destroyAllWindows()
        self.close()
                     
       
#%% Executuon
             
# [GUI 개념] QApplication은 Qt 이벤트 시스템을 준비, app.exec_()는 클릭/창 이벤트를 반복 처리하는 이벤트 루프.
# 객체 생성자 __init__과 이벤트 루프는 다른 역할이다. 소켓 수신 스레드 같은 구조가 여기 있는 것은 아니다.
app=QApplication(sys.argv) #sys.argv: path of python file
win=DogSpeciesRecognition() 
win.show()
app.exec_()