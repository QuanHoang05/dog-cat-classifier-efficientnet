# Dog vs. Cat Image Classifier using EfficientNetB0

Dự án phân loại hình ảnh Chó và Mèo sử dụng kỹ thuật **Transfer Learning** với mạng nơ-ron **EfficientNetB0** tiền huấn luyện (pretrained) trên tập dữ liệu ImageNet, được xây dựng bằng thư viện **TensorFlow/Keras**. 

Mô hình đạt độ chính xác ấn tượng lên tới **99.2%** trên tập dữ liệu kiểm thử (Test set).

---

## 🌟 Tính Năng Nổi Bật
* **Quy trình xử lý dữ liệu chuẩn:** Tự động hóa việc phân chia tập dữ liệu thành các tập Train/Validation/Test theo tỷ lệ `70/20/10` sử dụng phương pháp chia stratified (`train_test_split` từ Scikit-Learn) để giữ cân bằng tỷ lệ các lớp.
* **Tăng cường dữ liệu (Data Augmentation):** Sử dụng `ImageDataGenerator` của Keras để xoay, thu phóng, dịch chuyển và lật ảnh giúp mô hình chống quá khớp (overfitting) và tổng quát hóa tốt hơn.
* **Mô hình mạnh mẽ:** Kết hợp giữa bộ trích xuất đặc trưng EfficientNetB0 với các lớp tùy chỉnh (Dense, Dropout) thích hợp cho bài toán phân loại nhị phân (Binary Classification).
* **Quản lý huấn luyện tự động:** Sử dụng callback `EarlyStopping` để dừng quá trình huấn luyện khi độ chính xác trên tập validation đạt điểm tối ưu nhằm tiết kiệm thời gian, cùng `ModelCheckpoint` để lưu lại mô hình tốt nhất (`best_model.keras`).
* **Dự đoán nhanh (Inference):** Hàm dự đoán trực quan `predict_image` giúp kiểm tra nhanh một đường dẫn ảnh ngẫu nhiên, hiển thị kết quả phân loại (Chó hoặc Mèo) trực tiếp trên giao diện đồ thị `matplotlib`.

---

## 📊 Kết Quả Huấn Luyện
Sau 14 epochs huấn luyện (dừng sớm do kích hoạt Early Stopping):
* **Test Accuracy:** `99.20%`
* **Test Loss:** `0.0237`

Mô hình cho thấy khả năng hội tụ cực kỳ nhanh và hoạt động ổn định trên cả tập kiểm thử nhờ sức mạnh trích xuất đặc trưng của EfficientNetB0.

---

## 🏗️ Kiến Trúc Mô Hình (Model Architecture)
Mô hình sử dụng mạng **EfficientNetB0** làm base model (đóng băng trọng số huấn luyện từ ImageNet) và thêm một Classification Head tùy chỉnh:

```text
Input (224x224x3) ──> [ EfficientNetB0 Base (Frozen) ] 
                   ──> [ GlobalAveragePooling2D ]
                   ──> [ Dense (256 units, ReLU) ]
                   ──> [ Dropout (rate=0.5) ]
                   ──> [ Dense (1 unit, Sigmoid) ] ──> Output (0: Mèo, 1: Chó)
```

---

## 📁 Cấu Trúc Thư Mục Dự Án
```text
├── amino.ipynb          # Jupyter Notebook chứa toàn bộ mã nguồn huấn luyện
├── README.md            # Tài liệu giới thiệu dự án
└── .gitignore           # Cấu hình bỏ qua các tệp dữ liệu lớn không cần thiết
```

*Lưu ý:* Khi chạy trên môi trường Google Colab hoặc máy cá nhân, bộ dữ liệu gốc `PetImages.zip` (khoảng 824MB) sẽ được tải xuống và giải nén tại thư mục `/content/PetImages/` nhưng sẽ không được đẩy lên GitHub để tuân thủ giới hạn kích thước tệp của GitHub.

---

## 💻 Yêu Cầu Cài Đặt (Requirements)
Để chạy notebook trên môi trường cục bộ, hãy cài đặt các thư viện cần thiết sau:

```bash
pip install tensorflow keras pandas numpy matplotlib scikit-learn pillow opencv-python gdown
```

---

## 🚀 Hướng Dẫn Sử Dụng
1. Mở file [amino.ipynb](amino.ipynb) bằng Google Colab hoặc Jupyter Notebook.
2. Chạy tuần tự các ô mã nguồn (cells) để:
   * Kết nối với Google Drive để lưu checkpoint.
   * Tải và giải nén bộ dữ liệu `PetImages`.
   * Thực hiện phân chia dữ liệu và huấn luyện mô hình.
   * Đánh giá mô hình trên tập kiểm thử (Test set).
3. Sử dụng hàm dự đoán đã viết sẵn để test ảnh mới:
   ```python
   predict_image('đường_dẫn_đến_ảnh_của_bạn.jpg')
   ```
