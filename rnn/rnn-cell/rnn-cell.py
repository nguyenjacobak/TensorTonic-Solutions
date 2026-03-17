import numpy as np

def rnn_cell(x_t: np.ndarray, h_prev: np.ndarray, 
             W_xh: np.ndarray, W_hh: np.ndarray, b_h: np.ndarray) -> np.ndarray:
    """
    Thực hiện RNN cell forward pass theo chuẩn TensorTonic (Batch first).
    
    Shapes:
    x_t: (batch_size, input_size)
    h_prev: (batch_size, hidden_size)
    W_xh: (hidden_size, input_size)
    W_hh: (hidden_size, hidden_size)
    b_h: (hidden_size,)
    """
    
    # 1. Tính toán dựa trên gợi ý: x @ W.T
    # Kết quả của x_t @ W_xh.T sẽ là (batch_size, hidden_size)
    input_part = np.dot(x_t, W_xh.T)
    
    # 2. Tính toán phần hidden state trước đó: h_prev @ W.T
    # Kết quả sẽ là (batch_size, hidden_size)
    hidden_part = np.dot(h_prev, W_hh.T)
    
    # 3. Cộng tất cả lại và cộng bias (bias sẽ tự động broadcast cho toàn bộ batch)
    pre_activation = input_part + hidden_part + b_h
    
    # 4. Áp dụng hàm tanh
    h_next = np.tanh(pre_activation)
    
    return h_next