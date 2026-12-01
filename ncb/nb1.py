import numpy as np

def sigmoid(z):
    return 1 / (1.0 + np.exp(-z))

class NB1:
    def __init__(self, K=7, H=25, D=94, lr=0.1, gamma=0.005, act="sigmoid", seed=67, iw=True):
        self.K = K
        self.lr = lr
        self.gamma = gamma
        self.act = act
        self.iw = iw
        self.rng = np.random.default_rng(seed)
        self.W1 = self.rng.uniform(-0.5, 0.5, (K, H, D))
        self.W2 = self.rng.uniform(-0.5, 0.5, (K, H))

    def hidden(self, pre_activation):
        if self.act == "sigmoid":
            h = sigmoid(pre_activation)
            return h, h * (1 - h)
        else:
            return np.where(pre_activation > 0, pre_activation, 0.01*pre_activation), np.where(pre_activation > 0, 1.0, 0.01)

    def select(self, x_idx):
        self.x = x_idx
        self.pre_activation = self.W1[:, :, x_idx].sum(axis=-1)
        self.h, self.deriv_h = self.hidden(self.pre_activation)
        self.y = sigmoid((self.W2 * self.h).sum(axis=-1))
        greedy_idx = int(self.y.argmax())
        arm = greedy_idx
        if self.rng.random() < self.gamma:
            arm = self.rng.integers(self.K)
        self.propensity = self.gamma / self.K + (1 - self.gamma) * (arm  == greedy_idx)
        return arm

    def update(self, arm, reward):
        pred = self.y[arm]
        grad = (pred - reward) * pred * (1-pred)
        if self.iw:
            grad *= 1.0 / self.propensity 
        deriv_preactivation = grad * self.W2[arm] * self.deriv_h[arm]
        self.W2[arm] -= self.lr * grad * self.h[arm]
        self.W1[arm][:, self.x] -= self.lr * deriv_preactivation[:, None]
