import numpy as np
import random
from Net import Net
from collections import defaultdict
import heapq

class DynaQPriorityScheduler:
    def __init__(self, net: Net,
                 alpha=0.80, gamma=0.99,
                 episodes=30000,
                 planning_steps=1, theta=1.0,
                 penalty=200,
                 target_reward=100,
                 # eps_type=3,
                 eps_start=1.0, eps_end=0.001, eps_decay_rate=0.00005):
        self.net = net
        self.alpha = alpha
        self.gamma = gamma
        self.episodes = episodes
        self.planning_steps = planning_steps
        self.theta = theta
        self.penalty = penalty
        self.target_reward = target_reward
        # assert eps_type in (1, 2, 3)
        # self.eps_type = eps_type
        self.Q = defaultdict(float)
        self.model = {}
        self.predecessors = defaultdict(list)
        self.pqueue = []
        self.max_queue_size = 7
        self.avg_rewards = []
        self.avg_TD = []
        self.ep_points = []
        self.episode_rewards = []
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_rate = eps_decay_rate
        self.deadlock_counts = []
        self.evaluate_result = []
        self.episode_td_errors = []
        self.eval_history = []
        self.converged = False
        self.convergence_episode = None
        self.eval_history = []
        self.best_makespan = np.inf
        self.best_count = 0

        self.converged = False
        self.convergence_episode = None
        self.episode_makespan = []  # 每一代结果
        self.makespan_data = []  # 箱型图
        # self.td_list = []
        # self.progress_lambda = 0.0  # 势函数整形缩放系数
        # self.progress_beta = 0.3  # 冗余系数（MG之外的多余token影响较小）
    def state_to_key(self, M: np.ndarray, R: list):
        # 展平 token 剩余时间
        flat_R = tuple(tuple(tokens) for tokens in R)
        return tuple(M.tolist()) + flat_R

    def get_epsilon(self, ep: int) -> float:
        eps = self.eps_start - self.eps_decay_rate * ep
        return max(eps, self.eps_end)
        #  E = self.episodes
        #  if self.eps_type == 1:
        #      return 0.01 ** (ep / E)
        #  elif self.eps_type == 2:
        #      return 1 - 0.99 * (ep / E)
        #  else:
        #      return - (0.01 ** ((E - ep) / E)) + 1.01

    def select_action(self, state_key, enabled, epsilon):
        if random.random() < epsilon:
            return random.choice(enabled)
        qs = [self.Q[(state_key, a)] for a in enabled]
        max_q = max(qs)
        return random.choice([a for a, q in zip(enabled, qs) if q == max_q])

    #  def reachable_graph(self):
    #      sys_state = [tuple(self.net.M0)]  # 所有可达状态
    #      unlist = [tuple(self.net.M0)]  # 待扩展的状态
    #      deadlocks = []
    #
    #      while unlist:
    #          current = np.array(unlist.pop(0))  # 取出第一个待扩展状态
    #          enable_t = []
    #
    #          # 检查每个变迁是否可发射
    #          enable_t = list(self.net.enabled(current))
    #
    #          if not enable_t:
    #              deadlocks.append(tuple(current))
    #              continue
    #          # 对所有可发射的变迁生成新状态
    #          for t in enable_t:
    #              new_state = current + self.net.post[:, t] - self.net.pre[:, t]
    #              if tuple(new_state) not in sys_state:
    #                  sys_state.append(tuple(new_state))
    #                  unlist.append(tuple(new_state))
    #
    #      return sys_state,deadlocks

    #      # ====== 新增：只对“工序库所”计算权重（times[p] > 0） ======
    #  def _compute_operation_weights(self):
    #          pre, post, times = self.net.pre, self.net.post, self.net.times
    #          P, T = pre.shape
    #          op_mask = np.zeros(P, dtype=bool)
    #          for p in range(P):
    #              if times[p] > 0:  # 普通操作库所
    #                  op_mask[p] = True
    #              elif not np.any(post[p, :]):  # 起始库所（无前置变迁）
    #                  op_mask[p] = True
    #              elif not np.any(pre[p, :]) and self.net.MG[p] > 0:  # 结束库所（无后置变迁，且目标有token）
    #                  op_mask[p] = True
    #          # 反向图：从目标库所多源BFS
    #          INF = float('inf')
    #          dist = [INF] * P  # 距离目标状态的各库所距离
    #          goals = [p for p in range(P) if self.net.MG[p] > 0 and not np.any(self.net.pre[p, :])]
    #          q = deque()
    #          for g in goals:
    #              dist[g] = 0.0
    #              q.append(g)  # 初始目标库所（除去资源库所）
    #          # 反向扩展：u 是某变迁的输出库所（post[u,t] > 0），找其前置库所 v（pre[v,t] > 0）
    #          while q:
    #              u = q.popleft()
    #              for t in range(T):
    #                  if post[u, t] > 0:  # u 是 t 的输出库所
    #                      for v in np.where(pre[:, t] > 0)[0]:  # v 是 t 的前置库所
    #                          if self.net.times[v] > 0 or not np.any(self.net.post[v, :]):
    #                             nd = dist[u] + (float(times[v]) if times[v] > 0 else 0.0)
    #                             if nd < dist[v]:
    #                                dist[v] = nd
    #                                q.append(v)
    #
    #          # 将 dist → 权重；只对操作库所映射，资源库所置 0
    #          finite_op = [dist[p] for p in range(P) if op_mask[p]]
    #          # 没有可达的工序库所，退化为全 0
    #          if not finite_op:
    #              w = np.zeros(P, dtype=float)
    #              return w
    #
    #          max_d = max(finite_op) if max(finite_op) > 1e-9 else 1.0
    #          w = np.zeros(P, dtype=float)
    #          for p in range(P):
    #              d = dist[p]
    #              if d == INF:
    #                  w[p] = 0  # 资源库所
    #              else:
    #                  # 越近权重越大：1 ~ 2 的线性映射
    #                  w[p] = 1.0 + (max_d - d) / max_d   # 操作库所、起始库所、结束库所
    #
    #          # 权重做均值=1归一化
    #          op_vals = w[op_mask]
    #          mean_op = op_vals.mean() if op_vals.size > 0 else 1.0
    #          if mean_op > 1e-9:
    #              w[op_mask] = w[op_mask] / mean_op
    #          return w

    #      # 工序导向的“加权距离”（势函数 Φ）
    #  def _weighted_distance(self, M, MG, w):
    #      deficit = np.maximum(MG - M, 0.0)
    #      surplus = np.maximum(M - MG, 0.0)
    #      return float(np.dot(w, deficit + self.progress_beta * surplus))  # "dot"为点积

    def train(self):
        #  rg, deadlocks = self.reachable_graph()
        import time as timer
        start_time = timer.time()
        self.episode_rewards = []
        deadlock_in_window = 0
        for ep in range(1, self.episodes + 1):
            epsilon = self.get_epsilon(ep)
            ep_reward = 0.0
            ep_td_list = []
            M = self.net.M0.copy()
            R = [[0]*M[p] for p in range(self.net.P)]
            state_key = self.state_to_key(M, R)
            is_deadlock = False
            completion_times = 0
        #      # 每个 episode 计算一次“工序导向”权重 + 初始势 Φ(M0)
        #      weights = self._compute_operation_weights()
        #      prev_phi = self._weighted_distance(M, self.net.MG, weights)
            while True:
                if np.array_equal(M, self.net.MG) and all(all(tt == 0 for tt in tokens) for tokens in R):
                    break
                enabled = list(self.net.enabled(M))
                if not enabled:
                    break
                action = self.select_action(state_key, enabled, epsilon)
                pre_places = np.where(self.net.pre[:, action] > 0)[0]
                # 更新时间列表R
                wait = 0
                for p in pre_places:
                    token_times = R[p]
                    if all(tt > 0 for tt in token_times):
                        wait = max(wait, min(token_times))  # 等最早完成的托肯
                    else:
                        wait = max(wait, 0.0)
                for p in range(self.net.P):
                    R[p] = [max(0, tt - wait) for tt in R[p]]
                # 更新状态M
                M = M - self.net.pre[:, action] + self.net.post[:, action]
                # 消耗前置库所的一个托肯
                for p in pre_places:
                    for i, tt in enumerate(R[p]):
                        if tt == 0:
                            del R[p][i]
                            break

                # 在后置库所生成新托肯
                post_places = np.where(self.net.post[:, action] > 0)[0]
                for p in post_places:
                    if self.net.times[p] > 0:
                        R[p].append(int(self.net.times[p]))
                    else:
                        R[p].append(0)

                # exec_time = max(exec_time, float(self.net.times[p]))
                # reward = - wait
                # ======== 只改“每步小惩罚”：线性时间惩罚 + 势函数整形 ========
                # potential-based shaping: shaping = gamma*Phi(s') - Phi(s)
                # phi_curr = prev_phi
                # phi_next = self._weighted_distance(M, self.net.MG, weights)

                # 先假设非终止，下面若终止再把 phi_next 置 0 重算 shaping
                # shaping = self.gamma * phi_next - phi_curr  # gamma保持和QL一致，以保证不会改变最优策略并且提高收敛速度
                # base = - wait
                # reward = base + self.progress_lambda * shaping
                # ==========================================================
                reward = - wait
                ep_reward += reward
                done = False
                is_deadlock = False
                is_target = False
                completion_times += wait
                if np.array_equal(M, self.net.MG):
                    reward += self.target_reward
                    ep_reward += self.target_reward
                    is_target = True
                    makespan = completion_times
                    self.episode_makespan.append(makespan)
                    # 终点：设 Φ(terminal)=0，按 PBRS 规范重算 shaping，叠加终点奖励
                    # phi_next = 0.0
                    # shaping = self.gamma * phi_next - phi_curr
                    # reward = -wait + self.progress_lambda * shaping + 100.0
                    # ep_reward += (-wait + self.progress_lambda * shaping + 100.0)

                    done = True
                elif not list(self.net.enabled(M)):
                    reward -= self.penalty
                    ep_reward -= self.penalty
                    self.episode_makespan.append(np.nan)
                #  if not list(self.net.enabled(M)):
                    # 死锁：同样把 Φ(deadlock)=0，叠加大惩罚
                    # phi_next = 0.0
                    # shaping = self.gamma * phi_next - phi_curr
                    # reward = -wait + self.progress_lambda * shaping - self.penalty
                    # ep_reward += (-wait + self.progress_lambda * shaping - self.penalty)

                    done = True
                    is_deadlock = True

                #  prev_phi = phi_next

                next_key = self.state_to_key(M, R)
                # Q update on real experience
                max_q_next = 0.0
                if not done:
                    next_enabled = list(self.net.enabled(M))
                    max_q_next = max(self.Q[(next_key, a)] for a in next_enabled)
                td = reward + self.gamma * max_q_next - self.Q[(state_key, action)]
                # self.td_list.append(td)
                ep_td_list.append(td)
                self.Q[(state_key, action)] += self.alpha * td
                # 建立状态前驱模型，构建优先回放列表
                if not is_deadlock and not is_target:
                    #  把普通状态转换和到达目标状态的转换进行回放
                    self.model[(state_key, action)] = (next_key, reward)
                    self.predecessors[next_key].append((state_key, action))
                    if abs(td) > self.theta:
                        if len(self.pqueue) < self.max_queue_size:
                            heapq.heappush(self.pqueue, (-abs(td), state_key, action))
                    # 如td差值大于theta，则按照td大小按顺序推入pqueue列表（最小堆），确保其能被优先回放
                # 滚动回放：持续回放前驱的经验条目（回放次数：planning_steps，经验条目大小：max_queue_size）
                for _ in range(self.planning_steps):
                    if not self.pqueue:
                        break
                    _, s, a = heapq.heappop(self.pqueue)
                    s_next, r = self.model[(s, a)]
                    enabled_s_next = list(self.net.enabled(np.array(s_next[:self.net.P])))
                    max_q_s_next = 0.0
                    if enabled_s_next:
                        max_q_s_next = max(self.Q[(s_next, a2)] for a2 in enabled_s_next)
                    td2 = r + self.gamma * max_q_s_next - self.Q[(s, a)]
                    self.Q[(s, a)] += self.alpha * td2
                    enabled_s = list(self.net.enabled(np.array(s[:self.net.P])))
                    max_q_s = 0.0
                    if enabled_s:
                        max_q_s = max(self.Q[(s, ap)] for ap in enabled_s)
                    for s_prev, a_prev in self.predecessors[s]:
                        r_prev = self.model[(s_prev, a_prev)][1]
                        td_prev = r_prev + self.gamma * max_q_s - self.Q[(s_prev, a_prev)]
                        if abs(td_prev) > self.theta:
                            if len(self.pqueue) < self.max_queue_size:
                                heapq.heappush(self.pqueue, (-abs(td_prev), s_prev, a_prev))
                state_key = next_key
                if done:
                    break
            if is_deadlock:
                deadlock_in_window += 1
            self.episode_rewards.append(ep_reward)
            self.episode_td_errors.append(np.mean(ep_td_list))
            if ep % 100 == 0:
                window = self.episode_rewards[-100:]
                window1 = self.episode_td_errors[-100:]
                avg = sum(window) / len(window)
                avg1 = sum(window1) / len(window1)
                self.avg_rewards.append(avg)
                self.avg_TD.append(avg1)
                self.ep_points.append(ep)
                self.deadlock_counts.append(deadlock_in_window)
                deadlock_in_window = 0  # 重置窗口计数

                window_data = self.episode_makespan[-100:]
                self.makespan_data.append(np.nanmean(window_data))

                try:
                    seq, makespan, _ = self.evaluate_policy()
                    print(f"Episode {ep}:  makespan={makespan}")
                    #  self.evaluate_result.append(makespan)
                    #  self.eval_history.append(makespan)
                    #
                    #  if makespan < self.best_makespan:
                    #      self.best_makespan = makespan
                    #      self.best_count = 1
                    #
                    #  elif makespan == self.best_makespan:
                    #      self.best_count += 1
                    #
                    #  else:
                    #      self.best_count = 0
                except Exception as e:
                    print(f"Episode {ep}: Failed to extract: {e}")
                    #  self.evaluate_result.append(np.nan)
                    #  self.eval_history.append(np.nan)
                    #  self.best_count = 0
                #  if self.best_count == 5:
                #      self.convergence_episode = ep
                #      self.convergence_time = timer.time() - start_time

        end_time = timer.time()
        elapsed = end_time - start_time
        #  print("Convergence episode:", self.convergence_episode)
        #  print("Convergence time:", self.convergence_time)
        print(f"Training completed in {elapsed:.2f} seconds.")

    def evaluate_policy(self):
        M = self.net.M0.copy()
        R = [[0]*M[p] for p in range(self.net.P)]
        time = 0
        path = []
        time_list = []
        while not (np.array_equal(M, self.net.MG) and all(all(tt == 0 for tt in tokens) for tokens in R)):
            en = self.net.enabled(M)
            if en.size == 0:
                raise RuntimeError("Deadlock during execution")
            key = self.state_to_key(M, R)
            qs = [self.Q[(key, t)] for t in en]
            max_q = max(qs)
            action = random.choice([t for t, q in zip(en, qs) if q == max_q])
            path.append(action)
            pre_places = np.where(self.net.pre[:, action] > 0)[0]
            wait = 0
            for p in pre_places:
                token_times = R[p]
                if all(tt > 0 for tt in token_times):
                    wait = max(wait, min(token_times))
                else:
                    wait = max(wait, 0)
            for p in range(self.net.P):
                R[p] = [max(0, tt - wait) for tt in R[p]]
            time += wait
            time_list.append(time)
            M = M - self.net.pre[:, action] + self.net.post[:, action]
            for p in pre_places:
                for i, tt in enumerate(R[p]):
                    if tt == 0:
                        del R[p][i]
                        break

            post_places = np.where(self.net.post[:, action] > 0)[0]
            for p in post_places:
                if self.net.times[p] > 0:
                    R[p].append(int(self.net.times[p]))
                else:
                    R[p].append(0)
        # if R.any():
        # time += float(max(R))
        return path, time, time_list
