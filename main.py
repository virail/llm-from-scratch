import math
# Applied on a row?
# returns immutable row
def softmax(A):
    O = [0 for _ in range(len(A))]
    biggest = A[0]
    # Max
    for a in A:
        biggest = a if a > biggest else biggest

    # Subtract max and exponentiate with total
    total = 0
    for i in range(0, len(A)):
        val = A[i] - biggest
        # exponent
        val = math.e**val
        O[i] = val
        # running total
        total += val

    for i in range(0, len(A)):
        O[i] /= total
        O[i] = round(O[i], 4)

    return O
    
print(softmax([2, 0, -1]))

# Takes two full matrices
# computes the matrix multiplication
# so takes rows from A and sums the multiplication with columns from B
def matmul(A, B):
    # check that this is allowed
    # check that it is a list?
    if A == None or A[0] == None or B == None or B[0] == None: return "ERROR"
    # checking that the columns of A
    # matches the rows of B
    if len(A[0]) != len(B): return "ERROR"

    # So should be matching
    # now performing the row and column summation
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
            # k is columns of A
            # l is rows of B
            # if we're doing it like this then we need to think
            # column 0 -> column 1 after completing all of B's Rows
            # so here we would be multiplying Column 0 of A first value
            # With each value in B's Row
            # so that's not right we need to go over A's columns and B's Row
            # so maybe we don't need 4 for loops?
            # just these two? and then some indexes we manually update?
            # so after completing a column of A multiplied by a row of B
            # we set that to be the value
        output[i][j] = total
        total = 0
        j += 1

    print(f"A: {len(A)}x{len(A[0])}, B: {len(B)}x{len(B[0])}, output: {len(output)}x{len(output[0])}")
    if len(A) != len(output) or len(B[0]) != len(output[0]): return "ERROR output not matching expected"
    return output

print(matmul([[1,0,0],[0,1,0],[0,0,1]], [[1,2,3,4,5],[6,7,8,9,10]]))
print(matmul([[2,0,0],[0,1,0],[0,0,1]], [[1,2,3,4,5],[6,7,8,9,10],[11,12,13,14,15]]))

# swaps rows with columns
def transpose(A):
    # so the diagonal stays the same A[0][0], A[1][1], ...
    # we get A[1][0] -> A[0][1]
    # A[2][3] -> A[3][2]
    B = [[0 for _ in range(len(A))] for _ in range(len(A[0]))]
    for i, row in enumerate(A):
        for j in range(len(B)):
            B[j][i] = row[j]

    return B

print(transpose([[1,0,0],[3,1,0],[0,9,1]]))

def attention(Q, K, V):
    # first step we matmul Q . Kt (transposed)
    # then we softmax that?
    # then we matmul the result with V
    # that is the output
    first = matmul(Q,transpose(K))
    print(first)
    soft = [0 for _ in range(len(first))]
    for i, row in enumerate(first):
        soft[i] = softmax(row)
    print(soft)
    output = matmul(soft, V)
    return output

print(attention([[1,0,1,0],[0,1,0,1],[1,1,0,0]], [[1,0,1,1],[0,1,1,0],[1,1,0,0],[0,0,1,1],[1,0,0,1]], [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,1,1]]))
