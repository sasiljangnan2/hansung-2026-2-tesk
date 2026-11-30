from pathlib import Path
import cv2 as cv
from cv_assets import read_image
import numpy as np

#%% 왼쪽, 가운데, 오른쪽 사진 읽기
files=['20261108_172112.jpg', '20261108_172108.jpg', '20261108_172109.jpg']
images=[]
for name in files:
    img=read_image('파노라마/'+name)
    img=cv.resize(img, (0,0), fx=0.5, fy=0.5)
    images.append(img)

img2=images[1]
sift=cv.SIFT_create()
keypoints=[]
descriptors=[]
for img in images:
    gray=cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    kp,des=sift.detectAndCompute(gray, None)
    keypoints.append(kp)
    descriptors.append(des)
kp2,des2=keypoints[1],descriptors[1]
transforms=[np.eye(3), np.eye(3), np.eye(3)]

#%% 양쪽 사진을 가운데 사진에 매칭
for i in [0,2]:
    kp1,des1=keypoints[i],descriptors[i]

    cv.setRNGSeed(0)
    flann_matcher=cv.DescriptorMatcher_create(cv.DescriptorMatcher_FLANNBASED)
    knn_match=flann_matcher.knnMatch(des1, des2, k=2)

    T=0.7
    good_match=[]
    for nearest1, nearest2 in knn_match:
        if nearest1.distance < T*nearest2.distance:
            good_match.append(nearest1)
    if len(good_match)<4:
        raise ValueError('사진 사이의 대응점이 부족합니다.')

    points1=np.float32([kp1[gm.queryIdx].pt for gm in good_match])
    points2=np.float32([kp2[gm.trainIdx].pt for gm in good_match])
    H, mask=cv.findHomography(points1, points2, cv.RANSAC)
    if H is None:
        raise ValueError('사진의 위치 변환을 계산하지 못했습니다.')
    transforms[i]=H
    print(files[i], '좋은 매칭:', len(good_match), '정상 대응점:', int(mask.sum()))

#%% 변환된 사진이 들어갈 가로 범위 계산
corners=[]
for img,H in zip(images,transforms):
    h,w=img.shape[:2]
    box=np.float32([[0,0], [0,h], [w,h], [w,0]]).reshape(4,1,2)
    corners.append(cv.perspectiveTransform(box,H))
points=np.concatenate(corners)
x_min=int(np.floor(points[:,:,0].min()))
x_max=int(np.ceil(points[:,:,0].max()))
move=np.float64([[1,0,-x_min], [0,1,0], [0,0,1]])
size=(x_max-x_min, img2.shape[0])

#%% 사진을 실제로 변형해 복사하고, 가운데 사진은 마지막에 덮기
panorama=np.zeros((size[1],size[0],3), np.uint8)
for i in [0,2,1]:
    img=images[i]
    H=move@transforms[i]
    warped=cv.warpPerspective(img, H, size)
    valid=np.full(img.shape[:2], 255, np.uint8)
    valid=cv.warpPerspective(valid, H, size, flags=cv.INTER_NEAREST)
    cv.copyTo(warped, valid, panorama)

#%% 결과 저장과 표시
output=Path(__file__).resolve().parent/'파노라마/파노라마_결과.png'
output.write_bytes(cv.imencode('.png',panorama)[1].tobytes())
print('파노라마 크기:', panorama.shape)
for i,img in enumerate(images):
    cv.imshow('Photo '+str(i+1), img)
scale=min(1.0, 1200/panorama.shape[1])
cv.imshow('Panorama', cv.resize(panorama, (0,0), fx=scale, fy=scale))
cv.waitKey()
cv.destroyAllWindows()
