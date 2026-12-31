import numpy as np

# now takes a 2d array
# normalises each row in one pass with no loop
def softmax(A):
    if A.size == 0: raise ValueError("softmax: row empty")
    if A[0].size == 0: raise ValueError("softmax: row empty")
    m = np.max(A, axis=1, keepdims=True) # (n, 1)
    E = np.exp(A - m) # (nxm) - (n, 1)
    S = np.sum(E, axis=1, keepdims=True)
    A = E / S
    
    return A

def attention(Q, K, V):
    S = Q @ K.T
    A = softmax(S)
    O = np.matmul(A, V)
    return S, A, O

if __name__ == "__main__":
    softmax(np.array([[1,2,3],[4,5,6]]))