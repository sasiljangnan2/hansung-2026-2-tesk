# -*- coding: utf-8 -*-
"""
Created on Sun Oct 22 21:29:04 2023

@author: BigData
"""
#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] LOG_DOG 2~7쪽; 5장 지역특징_2 3~30,36~38쪽. 이 파일은 SIFT 검출·기술자 예제.
# [빠른 찾기] LoG/DoG·옥타브·26이웃·36방향·128차원·KeyPoint. 매칭은 ch5_3_FLANN.py, 기하 검증은 ch5_4_RANSAC.py.
#
# [핵심 개념] SIFT = Scale-Invariant Feature Transform: 크기·회전 변화에 강인한 지역 특징.
# 검출(detector)은 특징의 위치·스케일을 찾고, 기술(descriptor)은 주변 패턴을 벡터로 나타낸다.
# Harris의 고정 크기 창과 달리 SIFT는 스케일을 함께 선택한다. 좌표 숫자가 안 변한다는 뜻은 아니다.
# [실행 흐름] 가우시안 스케일 공간 → DoG → 3차원 극점 → 불안정점 제거 → 방향 결정 → 기술자.
# 1) 가우시안 G(x,y,sigma) = exp(-(x*x+y*y)/(2*sigma*sigma))/(2*pi*sigma*sigma).
#    sigma가 클수록 세부 무늬가 사라진다. 피라미드는 크기를 절반으로 줄여 옥타브를 만든다.
# 2) L(x,y,sigma)=G(sigma)*I. DoG D=L(k*sigma)-L(sigma); *는 여기서 필터링을 뜻한다.
#    LoG는 가우시안 평활화와 라플라시안(2차 미분)의 결합. 정규 LoG는 sigma**2로 스케일을 보정한다.
#    DoG는 (k-1)*sigma**2*Laplacian(L)에 근사하므로 단순한 차영상으로 빠르게 계산할 수 있다.
# 3) 같은 층 8개 + 위층 9개 + 아래층 9개 = 26개 이웃보다 크거나 작은 극점을 후보로 선택.
#    강의의 옥타브 예: 가우시안 6장 → DoG 5장 → 위·아래가 있는 중간 3장에서 후보 탐색.
#    낮은 대비와 에지처럼 한 방향만 안정적인 점은 제외하고 위치·스케일을 미세 조정한다.
# 4) 그레이디언트 크기를 방향 히스토그램에 누적하여 지배적 방향을 정한다(36구간, 각 10도).
#    지배적 방향 기준으로 주변을 기술하므로 영상이 회전해도 비슷한 기술자를 얻는다.
# 5) 정규화된 16×16 주변을 4×4 블록으로 나누고 블록마다 8방향 히스토그램을 만든다.
#    [계산 공식] 4*4*8=128차원. 방향 결정의 36구간과 기술자 블록의 8구간을 구분한다.
#    기술자 정규화는 전체 밝기/대비 변화 영향을 줄인다. 모든 비선형 조명 변화에 완전 불변은 아니다.
# [비교] SIFT는 실수 기술자라 보통 L2 거리. BRIEF/ORB/BRISK 같은 이진 기술자는 보통 해밍 거리.
# 해밍 거리는 비트가 다른 위치 수: 1011101과 1001001의 거리는 2.
# 불변성은 심한 가림·극단적 시점·무늬 없는 영상까지 항상 인식한다는 보장이 아니다.
#endregion

import numpy as np
import cv2 as cv

img=cv.imread("mot_color70.jpg")
gray=cv.cvtColor(img, cv.COLOR_BGR2GRAY)
print("Gray shape: ", gray.shape)

# [핵심 개념] SIFT_create는 검출기 설정 객체 생성, 실제 특징 계산은 다음 detectAndCompute에서 수행.
# nfeatures=0은 검출 가능한 특징을 개수 제한 없이 반환, 500이면 좋은 특징 최대 500개 유지.
# nOctaveLayers=3은 강의의 비교 가능한 스케일 수. Gaussian 6장/DoG 5장 전체 수와 다르다.
# contrastThreshold가 커지면 낮은 대비 점을 더 제거. edgeThreshold가 커지면 에지 제거는 덜 하여 더 남긴다.
# sigma=1.6은 기본 초기 평활화 표준편차. 영상 크기와 특징 개수는 일대일로 정해지지 않는다.
sift=cv.SIFT_create()
#sift=cv.SIFT_create(500)
# [출력 해석] kp는 KeyPoint 객체들의 모음, des는 보통 (len(kp),128) float32 기술자 배열.
# None은 검출 영역을 제한하는 mask가 없다는 뜻. 영상에 특징이 없으면 des가 None일 수도 있다.
# 한 위치가 여러 주방향을 가지면 복수 KeyPoint가 생길 수 있다.
kp, des = sift.detectAndCompute(gray, None)
# [헷갈리는 점] KeyPoint_convert는 KeyPoint 객체에서 (x,y) 좌표만 꺼내는 함수이며 기술자를 반환하지 않는다.
# kp[i].pt=(x,y), angle=도 단위 주방향, response=강도, octave=검출 스케일 정보.
# OpenCV KeyPoint.size는 주변 영역의 '지름'이다(슬라이드의 반지름 표기와 구분).
# 공식 정의: https://docs.opencv.org/4.x/d2/d29/classcv_1_1KeyPoint.html
print("Keypoints:\n", cv.KeyPoint_convert(kp))
print("Number of Keypointd: ", len(kp))

# [출력 해석] DRAW_RICH_KEYPOINTS는 위치뿐 아니라 크기·방향도 원/선으로 그린다.
# 시각화된 원 크기는 특징 스케일을 표시하며 실제 물체 전체의 크기나 정확한 윤곽이 아니다.
gray = cv.drawKeypoints(gray, kp, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv.imshow("SIFT", gray)

cv.waitKey()
cv.destroyAllWindows()

