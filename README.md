# Penjelasan Kode CNN untuk Klasifikasi Gambar (Rock, Paper, Scissors)

Dokumen ini berisi penjelasan baris demi baris dari kode Python/Keras yang digunakan untuk membangun model Convolutional Neural Network (CNN) untuk klasifikasi gambar.

## 1. Mengimpor Library yang Diperlukan

```python
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
```
* `import numpy as np`: Mengimpor library NumPy yang digunakan untuk operasi komputasi numerik dan manipulasi array (array multi-dimensi).
* `import pandas as pd`: Mengimpor library Pandas yang biasanya digunakan untuk manipulasi dan analisis data berbentuk tabel (dataframe).
* `import tensorflow as tf`: Mengimpor library TensorFlow, yang merupakan framework utama untuk machine learning dan deep learning.
* `from tensorflow.keras.models import Sequential`: Mengimpor kelas `Sequential` dari Keras. Model Sequential digunakan untuk membuat arsitektur neural network di mana layer-layer ditumpuk secara berurutan.
* `from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D`: Mengimpor beberapa jenis layer untuk membangun CNN:
  * `Dense`: Fully connected layer (lapisan di mana semua neuron saling terhubung).
  * `Flatten`: Layer untuk mengubah data matriks 2D/3D dari gambar menjadi vektor 1D agar bisa dimasukkan ke layer `Dense`.
  * `Conv2D`: Layer konvolusi 2 dimensi untuk mengekstraksi fitur (seperti garis, sudut, dan tekstur) dari gambar.
  * `MaxPooling2D`: Layer pooling untuk mereduksi resolusi spasial (dimensi ukuran) gambar untuk mempercepat komputasi dan mengurangi risiko *overfitting*.
* `from tensorflow.keras.preprocessing.image import ImageDataGenerator`: Mengimpor fungsi generator yang berguna untuk melakukan preprocessing data gambar dan augmentasi gambar secara langsung.

## 2. Persiapan Data Latih dan Validasi

```python
dataset_path = "./rockpaperscissors"
```
* Baris ini mendefinisikan lokasi (path) folder dari dataset yang akan digunakan, yaitu folder "rockpaperscissors".

```python
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)
```
* `train_datagen = ImageDataGenerator(...)`: Membuat objek generator gambar.
* `rescale=1./255`: Melakukan normalisasi nilai piksel gambar dari rentang 0-255 menjadi rentang 0-1. Ini sangat penting agar model dapat dilatih dengan lebih cepat dan stabil.
* `validation_split=0.2`: Membagi dataset menjadi dua bagian: 80% data akan digunakan untuk *training* (pelatihan) dan 20% sisanya akan digunakan sebagai data *validation* (validasi).

```python
train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='training',
)
```
* `train_generator = train_datagen.flow_from_directory(...)`: Memuat gambar langsung dari direktori folder untuk dijadikan data latih.
* `dataset_path`: Sumber path gambar.
* `target_size=(150, 150)`: Mengubah resolusi seluruh gambar menjadi ukuran standar 150x150 piksel sebelum dimasukkan ke model.
* `batch_size=32`: Mengelompokkan data sehingga pada setiap iterasinya, model akan memproses 32 gambar sekaligus.
* `class_mode='categorical'`: Menyatakan bahwa klasifikasi ini merupakan *multi-class* (lebih dari 2 kelas) dan menggunakan representasi label *one-hot encoding*.
* `subset='training'`: Menandakan bahwa generator ini dikhususkan untuk mengambil bagian 80% data latih (*training*).

```python
validation_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
)
```
* Baris-baris ini mirip dengan pengaturan generator latih, tetapi dengan `subset='validation'`, yang menandakan generator ini akan memuat sisa 20% dataset untuk digunakan sebagai evaluasi model setelah tiap epoch pelatihan.

## 3. Membangun Arsitektur Model CNN

```python
model = Sequential([
    Conv2D(32, (3,3), activation= 'relu', input_shape = (150,150,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation= 'relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation= 'relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(512,activation= 'relu'),
    Dense(3, activation= 'softmax')
])
```
* `model = Sequential([...])`: Membangun susunan layer model dari awal hingga akhir.
* `Conv2D(32, (3,3), activation= 'relu', input_shape = (150,150,3))`: Lapisan Konvolusi pertama. Terdapat 32 filter/kernel berukuran 3x3. Menggunakan fungsi aktivasi `relu` (Rectified Linear Unit) untuk menambahkan sifat non-linearitas (membuang nilai negatif menjadi nol). `input_shape` mendefinisikan ukuran input gambar yaitu 150x150 dengan 3 channel warna (RGB).
* `MaxPooling2D(2,2)`: Mengurangi dimensi spasial matriks hasil konvolusi sebelumnya sebesar 2x2. Ini memperkecil ukuran parameter gambar.
* `Conv2D(64, (3,3), activation= 'relu')`: Lapisan Konvolusi kedua dengan jumlah filter yang bertambah menjadi 64 kernel.
* `MaxPooling2D(2,2)`: Pooling kedua untuk mereduksi dimensi kembali.
* `Conv2D(128, (3,3), activation= 'relu')`: Lapisan Konvolusi ketiga, dengan filter sejumlah 128 kernel.
* `MaxPooling2D(2,2)`: Pooling ketiga.
* `Flatten()`: Mengubah matriks/array 2D (hasil keluaran dari layer konvolusi dan pooling) menjadi array 1 dimensi. Hal ini wajib sebelum memasukkannya ke lapisan `Dense`.
* `Dense(512, activation= 'relu')`: Lapisan fully-connected tersembunyi (*hidden layer*) dengan jumlah 512 neuron dan fungsi aktivasi ReLU.
* `Dense(3, activation= 'softmax')`: Lapisan *output* (*output layer*) dengan 3 neuron (mewakili 3 kelas: gunting, batu, kertas). Fungsi aktivasi `softmax` dipakai agar setiap nilai keluaran diubah menjadi skor probabilitas dari 0.0 hingga 1.0 (dengan total probabilitas seluruh neuron = 1.0).

```python
model.summary()
```
* Mencetak ringkasan/tabel arsitektur yang menunjukkan detail tiap layer, *output shape*, dan jumlah parameter (bobot) dari model neural network.

## 4. Kompilasi dan Pelatihan Model

```python
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)
```
* `model.compile(...)`: Menyiapkan model untuk dilatih.
* `loss='categorical_crossentropy'`: Mendefinisikan *loss function* (fungsi kerugian) yang digunakan untuk menghitung seberapa jauh prediksi model terhadap label sebenarnya pada masalah multi-kelas (*categorical*).
* `optimizer='adam'`: Menggunakan algoritma *Adam Optimizer*, yang akan memperbarui bobot-bobot neural network secara otomatis berdasarkan gradient kerugian, supaya model menjadi makin akurat.
* `metrics=['accuracy']`: Merekam metrik "akurasi" untuk memantau seberapa banyak prediksi kelas yang benar dibandingkan total data selama proses training.

```python
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=10
)
```
* `model.fit(...)`: Memulai proses pelatihan (*training*) jaringan saraf tiruan (neural network).
* `train_generator`: Dataset gambar beserta label *training* yang disuplai oleh *ImageDataGenerator*.
* `validation_data=validation_generator`: Data validasi yang digunakan untuk menguji kemampuan model pada data baru (tidak ikut dilatihkan) setiap akhir epoch.
* `epochs=10`: Menentukan berapa kali model akan dilatih melewati keseluruhan data yang ada (total proses pembelajaran akan diulang 10 kali).
* Hasil pelatihan akan disimpan di dalam variabel `history`.

## 5. Evaluasi dan Prediksi Model

```python
val_loss, val_acc = model.evaluate(validation_generator)
```
* Melakukan evaluasi terakhir untuk menghitung *loss* dan akurasi (akurasi seberapa tepat model menebak gambar) dengan menggunakan dataset validasi. Keluaran baris kode ini akan memecah nilainya ke variabel `val_loss` dan `val_acc`.

```python
print(f'Validation loss: {val_loss}, Validation accuracy: {val_acc}')
```
* Mencetak nilai `val_loss` (Kerugian Validasi) dan `val_acc` (Akurasi Validasi) ke layar *console*.

```python
predictions = model.predict(validation_generator)
```
* `model.predict(...)`: Menggunakan model yang sudah dilatih tersebut untuk melakukan klasifikasi/prediksi massal terhadap semua gambar di dalam data generator validasi. Nilai yang dikembalikan merupakan list probabilitas tebakan untuk setiap gambar.

```python
print(predictions) # Output berupa probabilitas prediksi tiap kelas
```
* Menampilkan *array* probabilitas ke layar. Tiap elemen dari matriks output menunjukkan tingkat kecocokan gambar dengan masing-masing kelas (Indeks 0, 1, 2 = Gunting, Batu, Kertas, sesuai letak alfanumerik *class_mode*), dimana nilainya merupakan angka probabilitas dari fungsi `softmax`.
