# -*- coding: utf-8 -*-
"""
Created on Tue Oct 24 22:01:35 2023

@author: BigData
"""

#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 5장 지역특징_3 3~12쪽. 이 파일은 BF 전수 비교+거리 비율 검사.
# [빠른 찾기] 같은 입력을 FLANN으로 비교하는 파일은 ch5_3_FLANN.py. 속도 측정 범위는 start 위치부터 확인.
#
# [핵심 개념] 매칭은 좌표가 가까운 점이 아니라 기술자(주변 생김새)가 비슷한 점을 연결하는 과정.
# [실행 흐름] 특징 추출 → 최근접 후보 2개 → 거리 비율 검사 → (필요하면) RANSAC 기하 검증.
# SIFT의 L2 거리 d(a,b)=sqrt(sum((a[k]-b[k])**2)). 값이 작을수록 기술자가 비슷하다.
# [계산 공식] 최근접 거리 d1 / 두 번째 거리 d2 < T일 때 첫 후보 채택(이 코드 T=0.7).
# 예: d1=30,d2=50이면 0.6<0.7이므로 채택. 48/50=0.96이면 두 후보가 비슷하여 제외.
# T를 낮추면 조건이 엄격해져 채택 수가 줄거나 같아진다. 높이면 모호한 대응도 더 허용한다.
# knnMatch(k=2)는 최종 매칭 두 개가 아니라 각 query 기술자의 최근접 후보 두 개를 반환한다.
# DMatch.queryIdx는 des1/kp1 쪽, trainIdx는 des2/kp2 쪽, distance는 기술자 거리이다.
# imgIdx는 여러 train 영상 집합 중 어느 영상인가를 뜻하며 물체의 클래스 번호가 아니다.
# [빠른 매칭] BF(Brute Force)는 모든 후보를 비교: n,m개 d차원 기술자라면 대략 O(n*m*d).
# FLANN은 인덱스를 이용하는 근사 최근접 탐색. 속도와 정확도는 데이터·탐색 설정에 따라 절충된다.
# kd 트리는 축별 공간 분할 후 가지치기/백트래킹. 내려간 첫 리프가 반드시 최근접은 아니다.
# 강의의 분할 기준은 분산이 큰 축과 중앙값. 고차원에서는 효율이 떨어질 수 있어 근사 탐색을 쓴다.
# LSH(위치의존 해싱)는 가까운 벡터가 같은 버킷에 들어갈 확률을 높인다.
# 일반 해싱의 목표인 충돌 감소와 구분. 여러 해시 테이블로 이웃을 찾을 가능성을 높인다.
# [성능 평가] TP=참 대응을 채택, FP=거짓 대응을 채택, FN=참 대응을 놓침, TN=거짓 대응을 제외.
# 정밀도 precision=TP/(TP+FP); 재현율 recall=TP/(TP+FN); F1=2*precision*recall/(precision+recall).
# 정확도 accuracy=(TP+TN)/(TP+TN+FP+FN). 예: TP=8,FP=2,FN=4이면 P=0.8,R=2/3,F1≈0.727.
# ROC의 가로축 FPR=FP/(FP+TN), 세로축 TPR=recall. 큰 AUC가 일반적으로 더 좋은 순위 성능.
# [헷갈리는 점] 거리 비율 검사를 통과해도 기하적으로 틀린 대응이 남는다. RANSAC은 다음 검증 단계.
# 특징 수·매칭 수·정답 매칭 수는 서로 다르다. 좋은 매칭 개수만으로 정밀도/재현율은 계산 못 한다.
#endregion

import cv2 as cv
import numpy as np
import time
#%%
# [배열 읽기] [190:350,440:560]은 [y범위,x범위]. 높이160, 너비120인 ROI의 지역 좌표계에서 특징을 구한다.
# 원본 영상 위치가 필요하면 x에440,y에190을 더한다. 여기서는 잘라낸 모델과 다른 장면을 비교한다.
img1=cv.imread('mot_color70.jpg')[190:350, 440:560]
gray1=cv.cvtColor(img1, cv.COLOR_BGR2GRAY)

img2=cv.imread('mot_color83.jpg')
gray2=cv.cvtColor(img2, cv.COLOR_BGR2GRAY)


cv.imshow("IMG!", img1);cv.imshow("IMG2", img2)
cv.waitKey()
cv.destroyAllWindows()
#%%
sift=cv.SIFT_create()
# [출력 해석] kp1/kp2는 각 영상의 특징 위치·스케일·방향, des1/des2는 (특징수,128) 기술자.
# 특징 개수가 같을 필요는 없으며 같은 인덱스끼리가 정답 대응인 것도 아니다.
kp1, des1 =sift.detectAndCompute(gray1, None)
kp2, des2 =sift.detectAndCompute(gray2, None)
print("특징점 개수", len(kp1), len(kp2))
#%%
start=time.time()
#bf_matcher=cv.BFMatcher_create(cv.NORM_L2)
# [비교] BRUTEFORCE는 SIFT의 실수 기술자를 L2 기준으로 전수 비교한다.
# 이진 ORB로 바꾼다면 일반적으로 Hamming용 매처도 함께 바꿔야 한다.
bf_matcher=cv.DescriptorMatcher_create(cv.DescriptorMatcher_BRUTEFORCE)
# [함수 연결] des1의 각 행을 query로 하여 des2에서 가까운 후보 2개를 받는다.
# 반환은 보통 query마다 DMatch 두 개의 묶음. train 특징이 2개 미만이면 이 예제의 언패킹은 주의.
knn_match=bf_matcher.knnMatch(des1, des2, k=2)

# [계산 공식] d1/d2<T는 절대 거리 임계값 d1<T와 다르다. 둘째 후보 대비 첫째 후보의 뚜렷함을 검사.
# d2>0일 때 d1<T*d2와 같은 조건. 거리가 같으면 비율1이므로 T=0.7에서 제외한다.
T=0.7
good_match=[]
for nearest1, nearest2 in knn_match:
    if(nearest1.distance/nearest2.distance) < T:
       good_match.append(nearest1)
       
print("매칭에 걸린 시간", time.time()-start)

img_match=np.empty((max(img1.shape[0], img2.shape[0]), img1.shape[1]+img2.shape[1], 3), dtype=np.uint8)
# [시각화] 선은 전달한 good_match의 대응을 연결한다. 그림에 선을 그렸다고 모두 인라이어인 것은 아니다.
# NOT_DRAW_SINGLE_POINTS는 매칭되지 않은 독립 특징점 표시를 생략한다. 매칭 판정 기준을 바꾸지 않는다.
cv.drawMatches(img1, kp1, img2, kp2, good_match, img_match, flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
#cv.drawMatches(img1, kp1, img2, kp2, good_match, img_match, flags=cv.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)
cv.imshow("Good Matches", img_match)

cv.waitKey()
cv.destroyAllWindows()
