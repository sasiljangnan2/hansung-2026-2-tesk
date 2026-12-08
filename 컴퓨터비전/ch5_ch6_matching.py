# -*- coding: utf-8 -*-
"""
Created on Tue Nov 12 13:59:25 2024

@author: BigData
"""

#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 5장_6장 매칭 실습 2~4쪽; 5장 지역특징_3 29~45쪽.
# [실행 흐름] 모델/장면 → SIFT → FLANN → 비율 검사 → 대응 좌표 → RANSAC H → 모서리 변환.
# [빠른 찾기] SIFT 자세한 설명은 ch5_2_SIFT.py. 아래 이론은 실습 전체의 연결을 설명한다.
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
#
# [핵심 개념] 호모그래피 H는 두 평면 영상 사이의 투영 관계를 나타내는 3×3 행렬이다.
# 동차좌표로 s*[x2,y2,1]^T = H*[x1,y1,1]^T. 마지막 성분으로 나누어 실제 (x2,y2)를 얻는다.
# 스케일 배수는 같은 변환이므로 자유도는 8. 일반 위치의 대응점 최소 4쌍으로 추정한다.
# 4쌍이 있어도 점들이 한 직선에 몰리면 퇴화할 수 있다. 점이 많다는 것만으로 좋은 H는 아니다.
# 평면 물체, 또는 카메라가 거의 회전만 한 파노라마에 적합하다. 임의의 3D 장면 전체에 항상 맞진 않는다.
# [실행 흐름] 기술자 매칭의 지역 정보 → 여러 대응점의 공통 기하 관계로 광역 검증.
# RANSAC: 4쌍 무작위 선택 → H 가정 → 모든 점의 재투영 오차 검사 → 인라이어 집합 평가 → 반복.
# 인라이어는 H와 오차 임계값 안에서 일치하는 쌍. 아웃라이어는 잘못 연결되거나 모델과 맞지 않는 쌍.
# 최소제곱법은 큰 오차를 제곱하므로 아웃라이어에 민감. RANSAC은 합의 집합을 이용해 강인하게 추정한다.
# 강의 알고리즘은 충분한 인라이어로 H를 재추정하고 좋은 모델을 고른다. PROSAC은 대응 품질을 샘플 선택에 이용.
# [계산 공식/보충] 인라이어 비율 w, 최소 표본 s=4, 성공 확률 p라면 반복 수 N≈log(1-p)/log(1-w**s).
# 인라이어 비율이 낮으면 필요한 반복 수가 증가한다. 이 식은 독립 표본 가정의 이론적 참고값이다.
# [출력 해석] findHomography(points1,points2,RANSAC) → H, mask. H의 방향은 영상1 → 영상2.
# mask는 매칭 순서의 0/1 판정이며 영상 크기의 픽셀 마스크가 아니다. mask.sum()은 인라이어 수.
# perspectiveTransform은 점 좌표만 변환한다. warpPerspective는 실제 영상의 픽셀을 새 평면에 배치한다.
# reshape(4,1,2)는 점 4개, 각 점에 (x,y) 2성분. img.shape는 (높이,너비,채널), 점은 (x,y).
#endregion

import cv2 as cv
import numpy as np
#%%
img1=cv.imread('model3.jpg')
gray1=cv.cvtColor(img1, cv.COLOR_BGR2GRAY)
img2=cv.imread('scene.jpg')
gray2=cv.cvtColor(img2, cv.COLOR_BGR2GRAY)
cv.imshow("IMG!", img1);cv.imshow("IMG2", img2)
cv.waitKey(); cv.destroyAllWindows()
#%% detect and compute Keypoints
sift=cv.SIFT_create()
# [출력 해석] kp1/kp2는 각 영상의 특징 위치·스케일·방향, des1/des2는 (특징수,128) 기술자.
# 특징 개수가 같을 필요는 없으며 같은 인덱스끼리가 정답 대응인 것도 아니다.
kp1, des1 =sift.detectAndCompute(gray1, None)
kp2, des2 =sift.detectAndCompute(gray2, None)
print("특징점 개수", len(kp1), len(kp2))
#%% Keypoints of img1
#gray1 = cv.drawKeypoints(gray1, kp1, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
#cv.imshow("SIFT", gray1)
img = cv.drawKeypoints(img1, kp1, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv.imshow("SIFT", img)
cv.waitKey(); cv.destroyAllWindows()
#%% Matches
flann_matcher=cv.DescriptorMatcher_create(cv.DescriptorMatcher_FLANNBASED)
# [함수 연결] des1의 각 행을 query로 하여 des2에서 가까운 후보 2개를 받는다.
# 반환은 보통 query마다 DMatch 두 개의 묶음. train 특징이 2개 미만이면 이 예제의 언패킹은 주의.
knn_match=flann_matcher.knnMatch(des1, des2, k=2)

# [계산 공식] d1/d2<T는 절대 거리 임계값 d1<T와 다르다. 둘째 후보 대비 첫째 후보의 뚜렷함을 검사.
# d2>0일 때 d1<T*d2와 같은 조건. 거리가 같으면 비율1이므로 T=0.7에서 제외한다.
T=0.7
good_match=[]
for nearest1, nearest2 in knn_match:
    if(nearest1.distance/nearest2.distance) < T:
       good_match.append(nearest1)
#%%
print(len(good_match)); type(good_match)
print(good_match[0].queryIdx, good_match[0].trainIdx,good_match[0].distance, good_match[0].imgIdx)
#%% DrawMatches
img_mat=np.empty((max(img1.shape[0], img2.shape[0]), img1.shape[1]+img2.shape[1], 3), dtype=np.uint8)
# [시각화] 선은 전달한 good_match의 대응을 연결한다. 그림에 선을 그렸다고 모두 인라이어인 것은 아니다.
# NOT_DRAW_SINGLE_POINTS는 매칭되지 않은 독립 특징점 표시를 생략한다. 매칭 판정 기준을 바꾸지 않는다.
cv.drawMatches(img1, kp1, img2, kp2, good_match, img_mat, flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

cv.imshow("Good Matches", img_mat)
cv.waitKey(); cv.destroyAllWindows()
#%% Instance recognition
# [코드 연결] DMatch의 인덱스로 실제 좌표를 찾아 (좋은매칭수,2) float32 배열 두 개를 만든다.
# points1[i]와 points2[i]는 반드시 같은 대응 쌍이어야 한다. 각 영상에서 임의로 정렬하면 짝이 깨진다.
points1=np.float32([kp1[gm.queryIdx].pt for gm in good_match])
points2=np.float32([kp2[gm.trainIdx].pt for gm in good_match])
# [실행 흐름] H는 points1→points2 방향. 4쌍 이상·퇴화하지 않는 배치가 필요하며 실패하면 H=None 가능.
# RANSAC을 썼다고 good_match 자체가 자동으로 인라이어만 남는 것은 아니다. 필터하려면 반환 mask를 사용.
H, mask=cv.findHomography(points1, points2, cv.RANSAC)

h1, w1 = img1.shape[0], img1.shape[1]
h2, w2 = img2.shape[0], img2.shape[1]

# [배열 읽기] 원본 모델 모서리 4개를 (4,1,2)로 구성. w1-1,h1-1은 영상의 마지막 유효 픽셀 좌표.
# 모델의 모서리가 장면에서 어디에 대응하는지 H로 옮겨 물체 영역을 표시한다.
box1=np.float32([[0,0], [0, h1-1], [w1-1, h1-1], [w1-1,0]]).reshape(4,1,2)
# [헷갈리는 점] perspectiveTransform은 모서리 좌표를 변환하며 모델 사진 자체를 합성하지 않는다.
# 원근변환 결과 사각형은 일반적으로 기울어진 사변형이다. 단순한 축 정렬 사각형과 다를 수 있다.
box2=cv.perspectiveTransform(box1,H)

img2=cv.polylines(img2, [np.int32(box2)], True, (0,255,0),8)

img_match=np.empty((max(h1, h2), w1+w2, 3), dtype=np.uint8)
cv.drawMatches(img1, kp1, img2, kp2, good_match, img_match, flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

cv.imshow("matches and Homography", img_match)
cv.waitKey(); cv.destroyAllWindows()