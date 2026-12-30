import math
# Applied on a row?
# should I actually not mutate?
def softmax(A):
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
        A[i] = val
        # running total
        total += val

    for i in range(0, len(A)):
        A[i] /= total
        A[i] = round(A[i], 3)

    return A
    
print(softmax([2, 0, -1]))
