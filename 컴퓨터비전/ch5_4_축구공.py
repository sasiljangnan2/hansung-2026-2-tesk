import cv2 as cv
from cv_assets import read_image
import numpy as np

#%% 모델과 장면 읽기
img1=read_image('soccer_ball.JPG')
gray1=cv.cvtColor(img1, cv.COLOR_BGR2GRAY)

img2=read_image('soccer1.JPG')
gray2=cv.cvtColor(img2, cv.COLOR_BGR2GRAY)

cv.imshow('Model', img1); cv.imshow('Scene', img2)
cv.waitKey()
cv.destroyAllWindows()

#%% SIFT 특징점과 기술자 계산
sift=cv.SIFT_create()
kp1, des1=sift.detectAndCompute(gray1, None)
kp2, des2=sift.detectAndCompute(gray2, None)
print('특징점 개수:', len(kp1), len(kp2))

#%% FLANN 매칭 후 비슷한 후보가 겹치는 대응점 제외
flann_matcher=cv.DescriptorMatcher_create(cv.DescriptorMatcher_FLANNBASED)
knn_match=flann_matcher.knnMatch(des1, des2, k=2)

T=0.7
good_match=[]
for nearest1, nearest2 in knn_match:
    if nearest1.distance < T*nearest2.distance:
        good_match.append(nearest1)
print('좋은 매칭 개수:', len(good_match))
if len(good_match)<4:
    raise ValueError('호모그래피를 계산할 대응점이 부족합니다.')

#%% RANSAC으로 잘못된 대응점을 걸러 위치 변환 계산
points1=np.float32([kp1[gm.queryIdx].pt for gm in good_match])
points2=np.float32([kp2[gm.trainIdx].pt for gm in good_match])
H, mask=cv.findHomography(points1, points2, cv.RANSAC)
if H is None:
    raise ValueError('축구공의 위치 변환을 계산하지 못했습니다.')

h1, w1=img1.shape[0], img1.shape[1]
h2, w2=img2.shape[0], img2.shape[1]
box1=np.float32([[0,0], [0,h1-1], [w1-1,h1-1], [w1-1,0]]).reshape(4,1,2)
box2=cv.perspectiveTransform(box1, H)

#%% 찾은 영역의 사각형 중심과 내접원 반지름으로 원 표시
x,y,w,h=cv.boundingRect(box2)
center=(x+w//2, y+h//2)
radius=min(w,h)//2
cv.circle(img2, center, radius, (0,0,255), 2)
print('중심 좌표:', center)
print('반지름:', radius)

#%% 매칭과 검출 결과 확인
img_match=np.empty((max(h1,h2), w1+w2, 3), dtype=np.uint8)
cv.drawMatches(img1, kp1, img2, kp2, good_match, img_match,
               flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv.imshow('Good Matches', img_match)
cv.imshow('Soccer detection', img2)
cv.waitKey()
cv.destroyAllWindows()
