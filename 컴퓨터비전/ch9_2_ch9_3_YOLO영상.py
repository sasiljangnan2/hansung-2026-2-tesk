# -*- coding: utf-8 -*-
"""
Created on Tue Nov 21 14:03:16 2023

@author: BigData
"""

#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 9장 인식_YOLO_2 26~37쪽. 같은 YOLOv3 추론을 비디오의 각 프레임에 반복.
# [빠른 찾기] 프레임별 검출과 추적의 차이·FPS·종료 경로·박스 표현·다중 스케일 출력.
# 매 프레임 검출은 물체의 지속 ID를 유지하는 추적(MOT)이 아니다. 별도 연결 알고리즘은 없다.
#
# [핵심 개념] 분류=무엇인가, 검출=무엇+바운딩 박스, 분할=화소별 영역, 추적=프레임 사이 물체 연결.
# YOLO는 전체 영상을 한 번의 네트워크 순전파로 처리해 여러 위치의 박스와 부류 점수를 예측한다.
# [v1 이론] S×S 격자, 셀당 B박스(x,y,w,h,confidence), 셀당 공유 클래스 확률 C개.
# 출력=S*S*(5*B+C). S=7,B=2,C=20이면 7×7×30=1470개 값, 후보 박스 수는 7*7*2=98.
# 1470은 물체 수가 아니다. 98은 최종 검출 수가 아니다. 클래스 확률 C개는 v1에서 셀당 공유.
# GT 물체 중심이 들어간 셀이 담당. 그 셀의 박스 예측기 중 GT와 IoU가 가장 큰 것을 학습 담당으로 선택.
# v1 confidence의 목표는 P(object)*IoU(pred,GT), 부류별 점수는 confidence*P(class|object).
# v1 손실: 중심 x,y + 크기 sqrt(w),sqrt(h) + 물체/배경 confidence + 클래스 항.
# lambda_coord는 좌표 비중을 높이고 lambda_noobj는 많은 배경 항의 영향을 줄인다.
# v1은 셀당 클래스 공유와 거친 격자 때문에 작은 물체가 밀집하면 불리하다. 모든 YOLO 버전의 고정 제약은 아니다.
# [v3 실습] Darknet-53 백본과 다중 스케일 출력. 각 스케일 셀당 anchor 박스 3개.
# COCO는 80클래스: 후보 한 행 85값=좌표4+objectness1+클래스 점수80. v1의 30과 구분.
# 입력416이면 격자13/26/52, 입력448이면14/28/56. 후보 수=3*(세 격자의 셀 수 합).
# 416 입력은 총10647후보, 448 입력은 총12348후보. 출력 스케일 수=3과 셀당 박스 수=3은 다른 개념.
# [실행 흐름] 모델/클래스 읽기 → blob 전처리 → setInput → forward → 점수 필터 → 좌표 복원 → NMS → 표시.
# OpenCV blob은 (N,C,H,W). 기본 Keras 이미지 텐서 (N,H,W,C)와 축 순서가 다르다.
# box 중심(cx,cy), 크기(w,h)가 정규화되어 있으면 원본 너비/높이를 곱해 픽셀 단위로 복원한다.
# 왼쪽 위=(cx-w/2,cy-h/2). NMSBoxes는 [x,y,w,h], rectangle은 (x,y),(x+w,y+h)를 받는다.
# [계산 공식] IoU=교집합 면적/(A면적+B면적-교집합 면적). 0~1이며 클수록 겹침이 크다.
# NMS: 점수 최고 박스 유지 → 같은 부류에서 유지 박스와 IoU가 큰 후보 제거 → 남은 후보로 반복.
# 추론에는 GT가 없어 GT와 IoU를 직접 계산하지 않지만 NMS의 '예측 박스끼리 IoU'는 계산한다.
# 점수 임계값↑ → 점수가 낮은 후보를 더 제외. NMS IoU 임계값↑ → 겹침 제거 조건이 느슨해짐.
# [출력 점수 주의] 이론의 조건부 부류 확률과 라이브러리가 이미 곱해 준 점수를 구분한다.
# OpenCV Darknet Region 출력의 클래스 점수에는 objectness가 이미 반영될 수 있어 같은 값을 또 곱하면 이중 반영.
# 따라서 detection[4]를 곱하는지 여부는 출력 의미를 확인한다. 아래 코드의 실제 계산을 함께 읽는다.
# [참고] https://docs.opencv.org/4.x/d6/d0f/group__dnn.html
# OpenCV 구현 근거: https://github.com/opencv/opencv/blob/4.x/modules/dnn/src/layers/region_layer.cpp
#endregion

import numpy as np
import cv2 as cv
import sys

#%%

def construction_yolo_v3():
    f=open("coco_names.txt", 'r')
    # https://https://github.com/pjreddie/darknet/blob/master/data/coco.names
    class_names=[line.strip() for line in f.readlines()]
    
    model=cv.dnn.readNet("yolov3.weights", "yolov3.cfg")
    layer_names=model.getLayerNames()
    # [인덱스] getUnconnectedOutLayers의 층 번호는1부터 시작하므로 파이썬 layer_names에서 i-1로 조회한다.
    # 여러 출력층 이름을 forward에 주면 다중 스케일 예측 배열을 받는다.
    out_layers=[layer_names[i-1] for i in model.getUnconnectedOutLayers()]
    return model, out_layers, class_names

def yolo_detect(img, yolo_model, out_layers):
    height, width = img.shape[0], img.shape[1]
    # [배열 읽기] 원본BGR →448×448 resize/1/255/swapRB → (1,3,448,448) NCHW blob.
    # 원본의 너비·높이는 아래 박스 복원에 사용한다. 이 함수가 모델을 학습하거나 박스를 검출하는 것은 아니다.
    test_img = cv.dnn.blobFromImage(img, 1./255., (448, 448), (0, 0,0), swapRB=True)
    yolo_model.setInput(test_img)
    # [추론] setInput으로 입력을 정한 뒤 forward로 출력층들까지 순전파. 가중치 갱신/역전파는 없다.
    # 448입력 기본v3 출력은(588,85),(2352,85),(9408,85): 14²*3,28²*3,56²*3.
    # 합12348후보이고 최종 물체 수는 점수 필터와 NMS 이후 정해진다.
    output3=yolo_model.forward(out_layers)
    #print(output3); print(output3.shape)
    box, conf, id = [], [], []
    for output in output3:
        for vec85 in output:
            scores=vec85[5:]
            class_id=np.argmax(scores)
            # [현재 코드 주의] 이 실행문은 클래스 점수에objectness를 한 번 더 곱한다.
            # raw 조건부 확률을 받으면 의미 있는 결합이지만 OpenCV의Darknet Region은 보통 이미 곱한 점수를 반환한다.
            # 그 경우 objectness가 두 번 반영되어 점수가 더 작아질 수 있다. ch9_1_YOLOv3.py는 클래스 점수를 바로 쓴다.
            # 이론상의 점수 정의와 라이브러리 출력 형식을 구분하기 위해 현재 실행문은 유지하고 차이만 표시한다.
            confidence=scores[class_id]*vec85[4]
            if confidence > 0.5:
                centerx, centery = int(vec85[0]*width), int(vec85[1]*height)
                w, h = int(vec85[2]*width), int(vec85[3]*height)
                x, y = int(centerx-w/2), int(centery-h/2)
                # [현재 코드 주의] 아래는 두 모서리형[x1,y1,x2,y2]로 저장하지만 NMSBoxes는[x,y,w,h]형을 기대한다.
                # rectangle의두 점 형식과NMS입력 형식을 섞으면 겹침 계산이 의도와 달라진다.
                # 형식이 맞는 예제는 ch9_1_YOLOv3.py. 원래 실행문 변경 없이 개념 차이를 기록한다.
                box.append([x,y,x+w,y+h])
                conf.append(float(confidence))
                id.append(class_id)
                
    # [핵심 개념] 0.5는 점수 임계값, 0.4는NMS의IoU 임계값. 같거나 같은 역할의 숫자가 아니다.
    # 이 호출은 class_ids를 전달하지 않아 다른 클래스도 함께 억제할 수 있다. 부류별NMS와 구분한다.
    # 반환ind는 남길 박스의인덱스이지 좌표/점수 자체가 아니다. 버전별 반환 배열 형상도 확인한다.
    ind=cv.dnn.NMSBoxes(box, conf, 0.5, 0.4)
    objects=[box[i]+[conf[i]]+[id[i]] for i in range(len(box)) if i in ind]
    return objects

#%%Construct YOLO3

model, out_layers, class_names = construction_yolo_v3()
colors=np.random.uniform(0, 255, size=(len(class_names), 3))

#%% Check number of frames, elapsdes time to detect, fps

import time
start=time.time()
n_frame=0

#%% Input video and detect

#cap=cv.VideoCapture(0, cv.CAP_DSHOW)
# [영상 입력] 카메라/동영상에서 프레임을 순서대로 얻는다. cap.read()의 ret는 성공 여부, frame은 한 장의 영상.
# 파일 끝에서도 ret=False가 될 수 있다. 정상 루프 탈출 후 release로 장치를 해제한다.
cap=cv.VideoCapture("slow_traffic_small.mp4")
if not cap.isOpened():
    sys.exit("No camera or No Video")
    
while True:
    ret, frame = cap.read()
    # [현재 코드 주의] sys.exit는 예외로 프로그램을 끝내므로 아래 end/FPS 계산·release 줄까지 진행하지 않는다.
    # 파일 끝을 break로 다루는 코드와 실제 종료 경로가 다르다. 여기서는 동작 변경 없이 차이를 표시한다.
    if not ret:
        sys.exit("fail to get frame")
    
    res=yolo_detect(frame, model, out_layers)
    


    for i in range(len(res)):
        x1, y1, x2, y2, confidence, id = res[i]
        text=str(class_names[id])+"%.3f"%confidence
        cv.rectangle(frame, (x1,y1),(x2,y2), colors[i])
        cv.putText(frame, text, (x1, y1+30), cv.FONT_HERSHEY_PLAIN, 1.5, colors[id], 2)
        
        cv.imshow("Object detection by YOLO3", frame)
        # [현재 코드 주의] 이 증가는 프레임 while이 아니라 '검출 박스 for' 안에 있다.
        # 따라서 현재 n_frame은 표시한 검출 개수에 따라 증가하며 진짜 처리 프레임 수와 다르다(0박스면 증가 안 함).
        # FPS의 정의는 처리한 프레임 수/초. 현재 숫자를 엄밀한 FPS로 해석하면 안 된다.
        n_frame+=1
    
    key=cv.waitKey(1)
    if key==ord('q'): break
#%%check elapsed time

# [계산 공식] FPS=Nframes/(end-start), 단위 frames/second. 같은 시간에 얼마나 많은 프레임을 처리했는가.
# 여기 측정 시간은 추론뿐 아니라 영상 읽기·표시 등을 포함하며, 위 n_frame 위치의 제약도 있다.
end=time.time()
print("Number of frames= ", n_frame, " Elaped time= ", end-start, "fps= ", n_frame/(end-start))

#%%
cap.release()
cv.destroyAllWindows()   
