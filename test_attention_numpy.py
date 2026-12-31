from attention_numpy import softmax, attention
import numpy as np
got = softmax(np.array([[2, 0, -1]]))
assert np.allclose(got, [0.844, 0.114, 0.042], atol=5e-4, rtol=0)
S, A, O = attention(np.array([[1,0,1,0],[0,1,0,1],[1,1,0,0]]), np.array([[1,0,1,1],[0,1,1,0],[1,1,0,0],[0,0,1,1],[1,0,0,1]]), np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,1,1]]))
assert len(S) == 3 and len(S[0]) == 5
assert len(A) == 3 and len(A[0]) == 5
assert len(O) == 3 and len(O[0]) == 4

assert abs(O[0][0] - 0.5535) < 1e-4
assert abs(O[2][2] - 0.6109) < 1e-4
for row in A:
    sum = 0
    for val in row:
        sum += val
    assert abs(sum - 1) < 1e-4