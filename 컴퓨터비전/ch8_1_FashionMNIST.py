from pathlib import Path
import tensorflow as tf
import tensorflow.keras.datasets as ds
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from tensorflow.keras.optimizers import Adam

tf.keras.utils.set_random_seed(7)

#%% 데이터 준비
(x_train, y_train), (x_test, y_test)=ds.fashion_mnist.load_data()
labels=y_train.copy()
class_names=['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
             'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

x_train=x_train.reshape(60000, 28, 28, 1)
x_test=x_test.reshape(10000, 28, 28, 1)
x_train=x_train.astype(np.float32)/255.0
x_test=x_test.astype(np.float32)/255.0
y_train=tf.keras.utils.to_categorical(y_train, 10)
y_test=tf.keras.utils.to_categorical(y_test, 10)

#%% CNN 모델 구성
cnn=Sequential()
cnn.add(Input(shape=(28,28,1)))
cnn.add(Conv2D(64, (3,3), strides=1, padding='same', activation='relu'))
cnn.add(MaxPooling2D(pool_size=(2,2), strides=2))
cnn.add(Conv2D(32, (3,3), strides=1, padding='valid', activation='relu'))
cnn.add(MaxPooling2D(pool_size=(2,2), strides=2))
cnn.add(Flatten())
cnn.add(Dense(units=100, activation='relu'))
cnn.add(Dense(units=10, activation='softmax'))

#%% 학습
cnn.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.001),
            metrics=['accuracy'])
hist=cnn.fit(x_train, y_train, batch_size=128, epochs=30,
             validation_data=(x_test, y_test), verbose=2)

#%% 훈련 데이터와 검증 데이터의 성능
train_res=cnn.evaluate(x_train, y_train, verbose=0)
val_res=cnn.evaluate(x_test, y_test, verbose=0)
print('Train loss:', train_res[0], 'accuracy:', train_res[1])
print('Validation loss:', val_res[0], 'accuracy:', val_res[1])

#%% 5~9번 영상의 정답과 5번 영상의 클래스별 확률
print('정답 번호:', labels[5:10])
print('클래스 이름:', [class_names[i] for i in labels[5:10]])
res=cnn.predict(x_train[5:6], verbose=0)[0]
print('x_train[5]의 클래스별 확률')
for name, probability in zip(class_names,res):
    print(f'{name}: {probability:.6f} ({probability*100:.4f}%)')
pred_class=np.argmax(res)
print('예측 클래스 번호:', pred_class)
print('예측 클래스 이름:', class_names[pred_class])

cnn.save(str(Path(__file__).with_name('fashion_mnist_cnn_trained.keras')))

#%% 정확도 그래프
plt.figure()
plt.plot(range(1,31), hist.history['accuracy'])
plt.plot(range(1,31), hist.history['val_accuracy'])
plt.title('Accuracy Graph')
plt.xlabel('epochs')
plt.ylabel('accuracy')
plt.legend(['train', 'validation'])
plt.grid()

#%% 손실 그래프
plt.figure()
plt.plot(range(1,31), hist.history['loss'])
plt.plot(range(1,31), hist.history['val_loss'])
plt.title('Loss Graph')
plt.xlabel('epochs')
plt.ylabel('loss')
plt.legend(['train', 'validation'])
plt.grid()

#%% 5~9번 영상과 클래스 이름
plt.figure(figsize=(12,3))
for i in range(5,10):
    plt.subplot(1,5,i-4)
    plt.imshow(x_train[i].reshape(28,28), cmap='gray')
    plt.title(f'{labels[i]}: {class_names[labels[i]]}')
    plt.xticks([]); plt.yticks([])
plt.tight_layout()
plt.show()
