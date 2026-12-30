import math
# Applied on a row
# returns immutable row
def softmax(A):
    if len(A) == 0: raise ValueError("Row has no length")
    O = [0 for _ in range(len(A))]
    biggest = A[0]
    for a in A:
        biggest = a if a > biggest else biggest

    total = 0
    for i in range(0, len(A)):
        val = A[i] - biggest
        val = math.e**val
        O[i] = val
        total += val

    for i in range(0, len(A)):
        O[i] /= total

    return O
    
# Takes two full matrices
# computes the matrix multiplication
# so takes rows from A and sums the multiplication with columns from B
def matmul(A, B):
    if not A or not B: raise ValueError("Matrices must not be empty")

    if not A[0] or not B[0]: raise ValueError("Empty rows")

    if len(A[0]) != len(B): raise ValueError(f"matmul [[{len(A)}x{len(A[0])}]] x [[{len(B)}x{len(B[0])}]]")

    total = 0
    i = 0
    j = 0
    output = [[0 for _ in range(len(B[0]))] for _ in range(len(A))]

    while True:
        if j == len(B[0]): 
            j = 0
            i += 1
        if i == len(A): break
        for k in range(0, len(A[0])):
            total += A[i][k] * B[k][j]
        output[i][j] = total
        total = 0
        j += 1

    return output


# swaps rows with columns
def transpose(A):
    B = [[0 for _ in range(len(A))] for _ in range(len(A[0]))]
    for i, row in enumerate(A):
        for j in range(len(B)):
            B[j][i] = row[j]
    return B

def attention(Q, K, V):
    S = matmul(Q,transpose(K))
    A = [0 for _ in range(len(S))]
    for i, row in enumerate(S):
        A[i] = softmax(row)
    O = matmul(A, V)
    return S, A, O

if __name__ == "__main__":
    print(softmax([2, 0, -1]))

    print(matmul([[1,0,0],[0,1,0],[0,0,1]], [[1,2,3,4,5],[6,7,8,9,10]]))
    print(matmul([[2,0,0],[0,1,0],[0,0,1]], [[1,2,3,4,5],[6,7,8,9,10],[11,12,13,14,15]]))

    print(transpose([[1,0,0],[3,1,0],[0,9,1]]))

    print(attention([[1,0,1,0],[0,1,0,1],[1,1,0,0]], [[1,0,1,1],[0,1,1,0],[1,1,0,0],[0,0,1,1],[1,0,0,1]], [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,1,1]]))
