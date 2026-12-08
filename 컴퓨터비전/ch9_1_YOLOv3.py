#region 기말 핵심 개념 (접어서 보기 가능)
# [PPT] 9장 인식_YOLO_2 25~33,39쪽. 여러 사진의 YOLOv3 검출과 결과 저장.
# [실행 흐름] 모델/이름 읽기 →448×448 전처리 →3스케일 출력 →점수 필터 →부류별 NMS →사각형/이름 표시.
# [관련 예제] 점수 계산 비교는 ch9_1_confidence_scores.py, 비디오는 ch9_2_ch9_3.py.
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

from pathlib import Path
import numpy as np
import cv2 as cv

path=Path(__file__).resolve().parent

#%% YOLOv3 모델 구성
def construction_yolo_v3():
    with open(path/'coco_names.txt') as f:
        class_names=[line.strip() for line in f.readlines()]
    # [모델 파일] cfg=네트워크 구조/설정, weights=학습된 가중치. coco_names.txt는 출력 클래스 이름 순서.
    # np.fromfile은 모델 파일의 바이트를 읽어 전달한다. 사진의 픽셀 배열과는 다른 입력이다.
    model=cv.dnn.readNetFromDarknet(
        np.fromfile(path/'yolov3 (1).cfg', dtype=np.uint8),
        np.fromfile(path/'yolov3.weights', dtype=np.uint8))
    layer_names=model.getLayerNames()
    # [인덱스] OpenCV 출력층 번호는 1부터, 파이썬 목록은 0부터 시작하므로 i-1로 이름을 조회한다.
    out_layers=[layer_names[i-1] for i in model.getUnconnectedOutLayers()]
    return model, out_layers, class_names

#%% 물체 검출과 겹치는 상자 제거
def yolo_detect(img, yolo_model, out_layers):
    height,width=img.shape[:2]
    # [배열 읽기] 1/255 픽셀 스케일,448×448 크기,swapRB=True로 BGR→RGB. 결과는 (1,3,448,448) NCHW.
    # 이 전처리는 아직 검출 결과가 아니다. setInput 후 forward가 학습된 가중치로 예측을 계산한다.
    test_img=cv.dnn.blobFromImage(img, 1./255., (448,448),
                                (0,0,0), swapRB=True)
    yolo_model.setInput(test_img)
    # [출력 해석] 448 입력의 v3 출력은 보통 (588,85),(2352,85),(9408,85). 각각14²*3,28²*3,56²*3개 후보.
    # 총12,348개 후보를 점수 필터와 NMS로 줄인다. v1의1470개 출력값/98개 박스와 구분한다.
    output3=yolo_model.forward(out_layers)
    box,conf,id=[],[],[]
    for output in output3:
        for vec85 in output:
            scores=vec85[5:]
            class_id=int(np.argmax(scores))
            # OpenCV 출력에는 물체 존재 확률이 이미 곱해져 있음
            # [출력 점수] vec85[5:]는 이 OpenCV Darknet Region 출력에서 objectness가 반영된 클래스 점수이다.
            # 여기서는 vec85[4]를 다시 곱하지 않는다. confidence_scores 예제와 다른 부분이다.
            # 점수가 높다는 것은 모델의 선택 근거이며 실제 정답률과 완전히 일치하는 확률 보장은 아니다.
            confidence=float(scores[class_id])
            if confidence>0.5:
                centerx=int(vec85[0]*width)
                centery=int(vec85[1]*height)
                w,h=int(vec85[2]*width),int(vec85[3]*height)
                x,y=int(centerx-w/2),int(centery-h/2)
                box.append([x,y,x+w,y+h])
                conf.append(confidence)
                id.append(class_id)

    # NMS에는 [왼쪽, 위쪽, 너비, 높이]로 전달
    # [좌표 형식] 저장한 box는[x1,y1,x2,y2], NMS가 받는 것은[x1,y1,width,height]이다.
    # 따라서 width=x2-x1,height=y2-y1로 변환한다. 표시용 rectangle은 두 모서리 좌표를 사용한다.
    nms_box=[[x1,y1,x2-x1,y2-y1] for x1,y1,x2,y2 in box]
    # [핵심 개념] id를 함께 전달해 같은 클래스 안에서만 겹친 후보를 억제한다.
    # 0.5는 점수 임계값,0.4는 NMS IoU 임계값. ind는 살아남은 박스들의 인덱스 목록이다.
    ind=cv.dnn.NMSBoxesBatched(nms_box, conf, id, 0.5, 0.4)
    # [출력 구조] 최종 한 물체는[x1,y1,x2,y2,confidence,class_id]의6개 값. 바깥 목록 길이가 최종 검출 수.
    # np.array(ind).flatten()은 인덱스 반환 형상을 1차원으로 맞춘다. 물체의 지속적인 추적 ID는 만들지 않는다.
    objects=[box[i]+[conf[i]]+[id[i]] for i in np.array(ind).flatten()]
    return objects

#%% 모델을 한 번 불러오고 사진별 검출
model,out_layers,class_names=construction_yolo_v3()
np.random.seed(7)
colors=np.random.uniform(0,255,size=(len(class_names),3))
output_dir=path/'yolo_results'
output_dir.mkdir(exist_ok=True)

for filename in ['dog.jpg', 'bus.jpg', 'chihuahua.jpg']:
    img=cv.imdecode(np.fromfile(path/'yolo_images'/filename,
                               dtype=np.uint8),cv.IMREAD_COLOR)
    res=yolo_detect(img,model,out_layers)
    draw_img=img.copy()
    print('\n'+filename)

    #%% 검출 상자와 클래스 이름, 확률 표시
    for i in range(len(res)):
        x1,y1,x2,y2,confidence,id=res[i]
        text=f'{i+1} {class_names[id]}: {confidence*100:.2f}%'
        # [시각화] 텍스트 폭을 계산해 이름이 영상의 오른쪽 경계를 벗어나지 않도록 x위치를 조절한다.
        # 박스 검출 위치/모델 점수는 바꾸지 않고 화면에 쓰는 글자의 위치만 조정한다.
        text_width=cv.getTextSize(text,cv.FONT_HERSHEY_PLAIN,1.4,2)[0][0]
        text_x=max(0,min(x1,img.shape[1]-text_width))
        cv.rectangle(draw_img,(x1,y1),(x2,y2),colors[id],2)
        cv.putText(draw_img,text,(text_x,max(y1-5,20)),
                   cv.FONT_HERSHEY_PLAIN,1.4,colors[id],2)
        print(f'{i+1}. {class_names[id]}: {confidence:.6f}')

    #%% 원본과 결과 영상 저장
    # [출력 파일] 원본과 검출 표시본을 각각 PNG로 인코딩해 저장. 학습 데이터나 모델 가중치 저장이 아니다.
    # 이 전체 예제는 사전 학습된 모델의 추론이며 fit/역전파는 호출하지 않는다.
    for suffix,image in [('original',img),('result',draw_img)]:
        success,encoded=cv.imencode('.png',image)
        if not success:
            raise OSError('영상 저장 실패')
        output_file=output_dir/f'{Path(filename).stem}_{suffix}.png'
        output_file.write_bytes(encoded.tobytes())

    cv.imshow('Original',img)
    cv.imshow('Object detection by YOLO3',draw_img)
    cv.waitKey()
    cv.destroyAllWindows()
