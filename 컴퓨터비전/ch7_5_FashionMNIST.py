from pathlib import Path
import tensorflow as tf
import tensorflow.keras.datasets as ds
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

tf.keras.utils.set_random_seed(7)

#%% 데이터 준비
(x_train, y_train), (x_test, y_test)=ds.fashion_mnist.load_data()
labels=y_train.copy()
class_names=['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
             'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

x_train=x_train.reshape(60000, 784)
x_test=x_test.reshape(10000, 784)
x_train=x_train.astype(np.float32)/255.0
x_test=x_test.astype(np.float32)/255.0
y_train=tf.keras.utils.to_categorical(y_train, 10)
y_test=tf.keras.utils.to_categorical(y_test, 10)

#%% 은닉층 64개, 32개로 모델 구성
dmlp=Sequential()
dmlp.add(Input(shape=(784,)))
dmlp.add(Dense(units=64, activation='relu'))
dmlp.add(Dense(units=32, activation='relu'))
dmlp.add(Dense(units=10, activation='softmax'))

#%% 학습
dmlp.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.001),
             metrics=['accuracy'])
hist=dmlp.fit(x_train, y_train, batch_size=128, epochs=30,
              validation_data=(x_test, y_test), verbose=2)

#%% 훈련 데이터와 검증 데이터의 성능
train_res=dmlp.evaluate(x_train, y_train, verbose=0)
val_res=dmlp.evaluate(x_test, y_test, verbose=0)
print('Train loss:', train_res[0], 'accuracy:', train_res[1])
print('Validation loss:', val_res[0], 'accuracy:', val_res[1])

#%% 첫 5장의 정답과 첫 번째 영상의 클래스별 확률
print('정답 번호:', labels[:5])
print('클래스 이름:', [class_names[i] for i in labels[:5]])
res=dmlp.predict(x_train[0:1], verbose=0)[0]
print('x_train[0]의 클래스별 확률')
for name, probability in zip(class_names,res):
    print(f'{name}: {probability:.8f} ({probability*100:.4f}%)')
print('예측 클래스:', class_names[np.argmax(res)])

dmlp.save(str(Path(__file__).with_name('fashion_mnist_trained.keras')))

#%% 정확도 그래프
plt.figure()
plt.plot(hist.history['accuracy'])
plt.plot(hist.history['val_accuracy'])
plt.title('Accuracy Graph')
plt.xlabel('epochs')
plt.ylabel('accuracy')
plt.legend(['train', 'validation'])
plt.grid()

#%% 손실 그래프
plt.figure()
plt.plot(hist.history['loss'])
plt.plot(hist.history['val_loss'])
plt.title('Loss Graph')
plt.xlabel('epochs')
plt.ylabel('loss')
plt.legend(['train', 'validation'])
plt.grid()

#%% 첫 5장의 영상과 클래스 이름
plt.figure(figsize=(12,3))
for i in range(5):
    plt.subplot(1,5,i+1)
    plt.imshow(x_train[i].reshape(28,28), cmap='gray')
    plt.title(f'{labels[i]}: {class_names[labels[i]]}')
    plt.xticks([]); plt.yticks([])
plt.tight_layout()
plt.show()
