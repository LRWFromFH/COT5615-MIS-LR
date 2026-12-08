# Part 2 - Multiclass classification
# Obective, gradient and hessian vector product for softmax
# E(W) = sum_i [logsumexp(x_i.T W) - y_i.T W.T x_i]
#        + (lam/2) * sum_{j < D+1} W[j, :]**2

import numpy as np

def softmax(scores):
    scores = np.asarray(scores, dtype=float)
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

def logsumexp(scores):
    scores = np.asarray(scores, dtype=float)
    m = np.max(scores, axis=1, keepdims=True)
    return m[:, 0] + np.log(np.sum(np.exp(scores - m), axis=1))

# Create one-hot matrix from labels
def one_hot(y, n_classes=None):
    y = np.asarray(y)
    if y.ndim == 2:
        return y.astype(float, copy=False)
    if y.ndim != 1:
        raise ValueError("y must be a 1D label vector or a 2D one-hot matrix")
    if n_classes is None:
        n_classes = int(np.max(y)) + 1
    return np.eye(n_classes, dtype=float)[y.astype(int)]


#         A <- A - mean(A, axis=1).
#    Works for (D+1, K) arrays
def gauge(A):
    A = np.asarray(A, dtype=float)
    return A - np.mean(A, axis=1, keepdims=True)


class SoftmaxObjective:
    def __init__(self, X, y, lam, n_classes=None):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y)
        self.Y = one_hot(self.y, n_classes=n_classes)
        self.lam = float(lam)

        self.n, self.p = self.X.shape
        self.K = self.Y.shape[1]

        # Bias is the final feature column
        self.reg_mask = np.ones(self.p)
        self.reg_mask[-1] = 0.0

        # counters for the spec (objective / gradient / HVP calls)
        self.n_obj = 0
        self.n_grad = 0
        self.n_hvp = 0

    # Return matrix view/copy and whether the input was flattened
    def _unpack(self, W):
        W = np.asarray(W, dtype=float)
        if W.ndim == 1:
            if W.size != self.p * self.K:
                raise ValueError(
                    f"flat parameter vector must have length {self.p * self.K}"
                )
            return W.reshape(self.p, self.K), True
        if W.shape != (self.p, self.K):
            raise ValueError(f"W must have shape {(self.p, self.K)}")
        return W, False

    @staticmethod
    def project(W):
        return gauge(W)

    def objective(self, W):
        self.n_obj += 1
        W, _ = self._unpack(W)
        W = gauge(W)

        scores = self.X @ W
        data_loss = np.sum(logsumexp(scores) - np.sum(self.Y * scores, axis=1))
        reg_loss = 0.5 * self.lam * np.sum(
            self.reg_mask[:, None] * (W ** 2)
        )
        return float(data_loss + reg_loss)

    def gradient_and_curvature(self, W):
        self.n_grad += 1
        W, was_flat = self._unpack(W)
        W = gauge(W)

        Z = softmax(self.X @ W) # softmax prob matrix
        G = self.X.T @ (Z - self.Y)
        G += self.lam * self.reg_mask[:, None] * W
        G = gauge(G)

        return (G.ravel() if was_flat else G), Z

    def hessian_vector_product(self, V, Z):
        # R_i = x_i.T V
        # J_i R_i = z_i * (R_i - z_i.T R_i)
        # H[V] = X.T Q + lam C V
        self.n_hvp += 1
        V, was_flat = self._unpack(V)
        V = gauge(V)

        R = self.X @ V
        weighted_mean = np.sum(Z * R, axis=1, keepdims=True)
        Q = Z * (R - weighted_mean)

        HV = self.X.T @ Q
        HV += self.lam * self.reg_mask[:, None] * V
        HV = gauge(HV)

        return HV.ravel() if was_flat else HV

    def predict_proba(self, X, W):
        W, _ = self._unpack(W)
        W = gauge(W)
        return softmax(np.asarray(X, dtype=float) @ W)

    def predict(self, X, W):
        return np.argmax(self.predict_proba(X, W), axis=1)

    # Mean multiclass cross-entropy
    def log_loss(self, X, y, W):
        Y = one_hot(y, n_classes=self.K)
        W, _ = self._unpack(W)
        W = gauge(W)
        scores = np.asarray(X, dtype=float) @ W
        per_example = logsumexp(scores) - np.sum(Y * scores, axis=1)
        return float(np.mean(per_example))

    def accuracy(self, X, y, W):
        y = np.asarray(y)
        if y.ndim == 2:
            y = np.argmax(y, axis=1)
        return float(np.mean(self.predict(X, W) == y))
