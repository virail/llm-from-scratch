from attention import softmax, attention, matmul
assert [round(num, 3) for num in softmax([2, 0, -1])] == [0.844, 0.114, 0.042]
S, A, O = attention([[1,0,1,0],[0,1,0,1],[1,1,0,0]], [[1,0,1,1],[0,1,1,0],[1,1,0,0],[0,0,1,1],[1,0,0,1]], [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,1,1]])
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

try:
    matmul([[1,0,0],[0,1,0]], [[1,0,0]])
except ValueError as e:
    msg = str(e) 
    assert "2x3" in msg and "1x3" in msg

raised = False

try:
    matmul([], [[1]])
except ValueError:
    raised = True

assert raised
