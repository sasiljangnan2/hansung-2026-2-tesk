# -*- coding: utf-8 -*-
"""
Created on Tue Nov 21 14:03:16 2023

@author: BigData
"""

import numpy as np
import cv2 as cv
import sys

#%%
def construction_yolo_v3():
    f=open("coco_names.txt", 'r')
    # https://https://github.com/pjreddie/darknet/blob/master/data/coco.names
    class_names=[line.strip() for line in f.readlines()]
    model=cv.dnn.readNet("yolov3-12.onnx")
    #https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/yolov3
    layer_names=model.getLayerNames()

    print("Number of layers =", len(layer_names))

    print("Unconnected Layers =",   model.getUnconnectedOutLayers())
   
    print("Output names =", model.getUnconnectedOutLayersNames())

    return model, class_names
#%%
def yolo_detect(img, model, class_names):

    h, w = img.shape[:2]

    boxed, scale, dx, dy = letterbox_image(img)

    blob = cv.dnn.blobFromImage(
        boxed,
        1/255.0,
        (416,416),
        swapRB=True
    )
    
    image_size = np.array([[h, w]], dtype=np.float32)

    # 입력 이름은 실제 모델 이름에 맞춰 수정 필요
    model.setInput(blob, "input_1")
    model.setInput(image_size, "image_shape")

    outputs = model.forward(
        model.getUnconnectedOutLayersNames()
    )

    boxes   = outputs[0] #박스 좌표 (y1, x1, y2, x2) (1, 10647, 4)
    scores  = outputs[1] #class 별 각 박스 발생 확률(1, 80, 10647)
    indices = outputs[2] # NMS 처리 후의 결과: batch_id, class_id, box_id
  
    #print("indices",indices)
    objects = []

    for idx in indices:
        #print("idx =", idx)
        batch_id = int(idx[0])
        class_id = int(idx[1])
        box_id   = int(idx[2])
        '''
        print("class from idx =", class_names[class_id])
        print(
                "argmax class =",
                class_names[np.argmax(scores[batch_id,:,box_id])
                ]
            )
        '''
        score = float(scores[batch_id, class_id, box_id] )

 
        y1, x1, y2, x2 = boxes[batch_id, box_id]

        x1 = int(np.clip(x1, 0, w-1))
        y1 = int(np.clip(y1, 0, h-1))
        
        x2 = int(np.clip(x2, 0, w-1))
        y2 = int(np.clip(y2, 0, h-1))
        
        objects.append(
            [x1, y1, x2, y2, score, class_id]
        )      
        
    return objects
#%%
def letterbox_image(img, size=(416,416)):
    
    h, w = img.shape[:2]
    
    scale = min(size[0]/w, size[1]/h)
    
    nw = int(w * scale)
    nh = int(h * scale)
    
    resized = cv.resize(img, (nw, nh))
    
    canvas = np.full(
    (size[1], size[0], 3),
    128,
    dtype=np.uint8
    )
    
    dx = (size[0] - nw) // 2
    dy = (size[1] - nh) // 2
    
    canvas[dy:dy+nh, dx:dx+nw] = resized
    
    return canvas, scale, dx, dy

#%%Construct YOLO3

model, class_names = construction_yolo_v3()
colors=np.random.uniform(0, 255, size=(len(class_names), 3))
#%% Check number of frames, elapsdes time to detect, fps

import time
start=time.time()
n_frame=0

#%% Input video and detect

#cap=cv.VideoCapture(0, cv.CAP_DSHOW)
cap=cv.VideoCapture("slow_traffic_small.mp4")
if not cap.isOpened():
    sys.exit("No camera or No Video")
    
while True:
    ret, frame = cap.read()
    if not ret:
        sys.exit("fail to get frame")
    
    objects=yolo_detect(frame, model, class_names)
    for x1, y1, x2, y2, conf, cls in objects:

        cv.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0,255,0),
            2
        )

        label = f"{class_names[cls]}:{conf:.2f}"

        cv.putText(
            frame,
            label,
            (x1, y1-10),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0,0,255),
            2
        )
        
 
        cv.imshow("Object detection by YOLO3", frame)
        n_frame+=1
    
    key=cv.waitKey(1)
    if key==ord('q'): break
#%%check elapsed time

end=time.time()
print("Number of frames= ", n_frame, " Elaped time= ", end-start, "fps= ", n_frame/(end-start))

#%%
cap.release()
cv.destroyAllWindows()   
