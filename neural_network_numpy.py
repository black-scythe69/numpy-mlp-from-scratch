# implementing batches

import numpy as np

rng = np.random.default_rng(0)

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([[0], [1], [1], [0]])
Xb = X.T
Yb = Y.T


batch_size = 4
n_inputs = 2
network_shape = [3, 4, 1]  # configurable network shape
L = len(network_shape)

w = [] # weights matrix
b = [] # biases matrix
h = [] # hidden and output layer ternsors
dw = [] # loss due to weights
db = [] # loss due to biases
dh = [] # loss due to hidden layers


# weights and biases allocation and initialisation

for i in range(0, len(network_shape)):
    w.append(rng.standard_normal((network_shape[i], n_inputs if i == 0 else network_shape[i-1] )))
    b.append(np.zeros((network_shape[i], 1)))
    h.append(np.zeros((network_shape[i], batch_size)))
    print("weight matrx: ", w[i].shape, "bias matrix: ", b[i].shape, "hidden matrix: ", h[i].shape)
dw, db, dh = [None]*L, [None]*L, [None]*L

    
n = 0.5
epochs = 10000

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def derivate_sigmoid(a):
    return a * (1 - a)

def forward(x):
    #x = x.reshape(n_inputs, batch_size)
    for i in range(len(network_shape)):
        h[i] = sigmoid(w[i] @ h[i-1] + b[i]) if i != 0 else sigmoid(w[i] @ x + b[i])
    

def mse(y_hat, y):
    return np.mean(np.square((y_hat - y)))

def backward(x, h, Y):
    #x = x.reshape(n_inputs, batch_size)
    m = x.shape[1]
    for i in range(len(network_shape)-1, -1, -1):
        if i == len(network_shape)-1 :
            dh[i] = 2 * (h[i] - Y) * derivate_sigmoid(h[i])
        
        else:
            dh[i] = w[i+1].T @ dh[i+1] * derivate_sigmoid(h[i])
            
        dw[i] = dh[i] @ (h[i-1] if i > 0 else x).T / m
        db[i] = dh[i].sum(axis=1, keepdims=True) / m
        
def sgd():
    for i in range(len(network_shape)):
        w[i][...] -= n * dw[i]
        b[i][...] -= n * db[i]
    
for epoch in range(epochs):
    forward(Xb)
    loss = mse(h[-1], Yb)
    backward(Xb, h, Yb)
    sgd()
    if epoch % 2000 == 0:
        print(loss, h[-1])

forward(Xb)
for i in range(0, batch_size):
    print(Xb[: , i], ":", h[-1][0, i])