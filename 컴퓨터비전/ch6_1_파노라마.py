#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 5장_6장 매칭 실습 5~7쪽; 지역특징_3의 호모그래피/RANSAC 응용.
# [실행 흐름] 3장 축소 → 각각 SIFT → 양쪽을 가운데에 매칭 → H → 캔버스 좌표 이동 → 픽셀 워핑 → 합성.
# [핵심 개념] 여러 영상의 공통 부분으로 같은 좌표계를 만들고 이어 붙이는 영상 정합(image stitching).
# 촬영 시 카메라 위치를 고정하고 방향을 돌리며 겹치는 부분을 확보하면 시차(parallax)를 줄일 수 있다.
# 특징이 없거나 겹침이 적으면 대응점 부족. 카메라가 이동한 입체 장면은 깊이별 시차로 한 H가 안 맞을 수 있다.
# 이 코드는 Stitcher.stitch를 호출하지 않고 특징 매칭/호모그래피/워핑을 직접 연결한다.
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
# [핵심 개념] 가운데 영상을 기준 좌표계로 두므로 자신의 변환은 단위행렬 I(3×3).
# 나머지 두 H는 '각 옆 영상→가운데 영상'. np.eye(3)은 원근 변형이 없는 항등 변환.
transforms=[np.eye(3), np.eye(3), np.eye(3)]

#%% 양쪽 사진을 가운데 사진에 매칭
for i in [0,2]:
    kp1,des1=keypoints[i],descriptors[i]

    cv.setRNGSeed(0)
    flann_matcher=cv.DescriptorMatcher_create(cv.DescriptorMatcher_FLANNBASED)
    # [계산 공식] 최근접/두 번째 거리 d1<T*d2로 모호한 대응 제외. 여기서 T=0.7은 비율 임계값.
    # RANSAC의 재투영 오차 임계값, 뒤의 영상 마스크와는 다른 개념이다.
    knn_match=flann_matcher.knnMatch(des1, des2, k=2)

    T=0.7
    good_match=[]
    for nearest1, nearest2 in knn_match:
        if nearest1.distance < T*nearest2.distance:
            good_match.append(nearest1)
    if len(good_match)<4:
        raise ValueError('사진 사이의 대응점이 부족합니다.')

    # [코드 연결] queryIdx는 현재 옆 영상, trainIdx는 가운데 영상의 kp2를 참조한다.
    # 같은 good_match 순서로 points1/2를 생성해야 쌍이 유지된다.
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
# [출력 해석] 모서리들을 모아 변환 후 필요한 최소·최대 x를 구한다.
# 음수 좌표를 저장할 수 없으므로 모든 영상을 오른쪽으로 평행이동할 move를 만든다.
points=np.concatenate(corners)
x_min=int(np.floor(points[:,:,0].min()))
x_max=int(np.ceil(points[:,:,0].max()))
move=np.float64([[1,0,-x_min], [0,1,0], [0,0,1]])
# [헷갈리는 점] 이 구현은 가로 범위만 넓히고 높이는 가운데 영상 높이로 고정한다.
# 따라서 위·아래로 벗어난 결과는 잘릴 수 있다. 전체 y 범위를 계산하는 일반화는 별도 구현이다.
size=(x_max-x_min, img2.shape[0])

#%% 사진을 실제로 변형해 복사하고, 가운데 사진은 마지막에 덮기
panorama=np.zeros((size[1],size[0],3), np.uint8)
for i in [0,2,1]:
    img=images[i]
    # [계산 공식] move @ transforms[i]는 '먼저 가운데 좌표계로 투영, 다음 캔버스 안으로 이동'.
    # 행렬 곱 순서를 반대로 쓰면 다른 변환이다. @는 행렬곱, *는 원소별 곱.
    H=move@transforms[i]
    warped=cv.warpPerspective(img, H, size)
    # [핵심 개념] 유효 영역 마스크도 같은 H로 변환. 픽셀이 검정인지로 유효성을 판단하지 않는다.
    # 마스크는 최근접 보간으로 0/255 라벨을 보존한다. 영상은 부드러운 보간을 쓸 수 있다.
    # RANSAC mask는 '대응점 판정', 여기 valid는 '영상 픽셀의 유효 영역'으로 서로 다르다.
    valid=np.full(img.shape[:2], 255, np.uint8)
    valid=cv.warpPerspective(valid, H, size, flags=cv.INTER_NEAREST)
    # [현재 구현] valid가 0이 아닌 위치만 복사. 가운데 영상을 마지막에 덮어 겹친 영역에서 우선한다.
    # 노출 차이 보정/깃털 블렌딩/최적 경계 선택은 이 코드에 없으므로 이음새가 보일 수 있다.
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
