import numpy as np

class Net:
    def __init__(self, pre: np.ndarray, post: np.ndarray, times: np.ndarray, M0: np.ndarray, MG: np.ndarray):
        self.pre = pre
        self.post = post
        self.times = times
        self.M0 = M0
        self.MG = MG
        self.P, self.T = pre.shape

    def enabled(self, M: np.ndarray) -> np.ndarray:
        """
        返回在当前标识M下可触发(使能)的变迁索引，仅根据M判断
        """
        can = (M[:, None] >= self.pre).all(axis=0)
        return np.where(can)[0]



