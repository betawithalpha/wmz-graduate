# ============================================================================
# 毕业设计：基于多种群的多目标粒子群优化算法
# 汪牧之
# ============================================================================

import numpy as np
import matplotlib.pyplot as plt
import warnings

# 1. 【关键】屏蔽 numpy 的除零/空数组警告 (保持控制台整洁)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# 2. 【关键】MacOS 字体配置 (解决方框乱码)
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Helvetica', 'DejaVu Sans', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


# ============================================================================
# 1. 测试函数 (MMF1)
# ============================================================================

def cal_obj_MMF1(x):
    """MMF1 测试函数"""
    if x.ndim == 1:
        x = x.reshape(1, -1)
    x1 = x[:, 0]
    x2 = x[:, 1]
    f1 = np.abs(x1 - 2)
    # 防止 sqrt 负数报错
    f2 = 1 - np.sqrt(np.maximum(f1, 0)) + 2 * (x2 - np.sin(6 * np.pi * f1 + np.pi)) ** 2
    return np.column_stack((f1, f2))


# ============================================================================
# 2. 快速非支配排序
# ============================================================================

def fast_nd_sort(obj):
    n = obj.shape[0]
    if n == 0:
        return np.array([]), {}
    if n == 1:
        return np.array([1]), {1: [0]}

    rank = np.zeros(n, dtype=int)
    domination_count = np.zeros(n, dtype=int)
    dominated_solutions = [[] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            i_dom = (obj[i, 0] <= obj[j, 0] and obj[i, 1] <= obj[j, 1]) and \
                    (obj[i, 0] < obj[j, 0] or obj[i, 1] < obj[j, 1])
            j_dom = (obj[j, 0] <= obj[i, 0] and obj[j, 1] <= obj[i, 1]) and \
                    (obj[j, 0] < obj[i, 0] or obj[j, 1] < obj[i, 1])

            if i_dom:
                dominated_solutions[i].append(j)
                domination_count[j] += 1
            elif j_dom:
                dominated_solutions[j].append(i)
                domination_count[i] += 1

    fronts = {1: []}
    for i in range(n):
        if domination_count[i] == 0:
            rank[i] = 1
            fronts[1].append(i)

    front_idx = 1
    while fronts.get(front_idx):
        next_front = []
        for i in fronts[front_idx]:
            for j in dominated_solutions[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    rank[j] = front_idx + 1
                    next_front.append(j)
        front_idx += 1
        if next_front:
            fronts[front_idx] = next_front

    return rank, fronts


# ============================================================================
# 3. 特殊拥挤距离 (修复空数组均值计算)
# ============================================================================

def special_crowding_distance(pos, objs, fronts):
    n = pos.shape[0]
    cd_x = np.zeros(n)
    cd_f = np.zeros(n)
    scd = np.zeros(n)

    for front_idx, front in fronts.items():
        if len(front) == 0:
            continue
        if len(front) == 1:
            scd[front[0]] = np.inf
            continue

        front = np.array(front)
        temp_pos = pos[front]
        temp_obj = objs[front]

        # 决策空间
        n_var = temp_pos.shape[1]
        for d in range(n_var):
            col = temp_pos[:, d]
            sorted_idx = np.argsort(col)
            cd_x[front[sorted_idx[0]]] = np.inf
            cd_x[front[sorted_idx[-1]]] = np.inf
            for i in range(1, len(front) - 1):
                range_d = np.max(col) - np.min(col)
                if range_d > 0:
                    cd_x[front[sorted_idx[i]]] += (col[sorted_idx[i + 1]] - col[sorted_idx[i - 1]]) / range_d

        # 目标空间
        n_obj = temp_obj.shape[1]
        for d in range(n_obj):
            col = temp_obj[:, d]
            sorted_idx = np.argsort(col)
            cd_f[front[sorted_idx[0]]] = np.inf
            cd_f[front[sorted_idx[-1]]] = np.inf
            for i in range(1, len(front) - 1):
                range_d = np.max(col) - np.min(col)
                if range_d > 0:
                    cd_f[front[sorted_idx[i]]] += (col[sorted_idx[i + 1]] - col[sorted_idx[i - 1]]) / range_d

        # 【修复】计算平均值前过滤掉 inf，防止空数组均值警告
        valid_cd_x = [cd_x[idx] for idx in front if cd_x[idx] != np.inf]
        valid_cd_f = [cd_f[idx] for idx in front if cd_f[idx] != np.inf]

        # 创新点3 特殊拥挤距离 (SCD) 融合策略
        # 计算当前前沿的平均拥挤度
        cd_x_avg = np.mean(valid_cd_x) if len(valid_cd_x) > 0 else 0
        cd_f_avg = np.mean(valid_cd_f) if len(valid_cd_f) > 0 else 0
        # 核心逻辑：若某粒子在任一空间表现突出，则取其最大值 (鼓励多样性) 否则取最小值，保持稳健
        for idx in front:
            if cd_x[idx] == np.inf or cd_f[idx] == np.inf:
                scd[idx] = np.inf
            elif cd_x[idx] > cd_x_avg or cd_f[idx] > cd_f_avg:
                scd[idx] = max(cd_x[idx], cd_f[idx])
            else:
                scd[idx] = min(cd_x[idx], cd_f[idx])

    return scd


# ============================================================================
# 4. 单一种群类
# ============================================================================

class SingleSwarm:
    def __init__(self, dim, pop_size, max_iter, lb, ub, swarm_id=0):
        self.dim = dim
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.lb = lb
        self.ub = ub
        self.swarm_id = swarm_id

        self.pop = np.random.uniform(lb, ub, (pop_size, dim))
        self.obj = cal_obj_MMF1(self.pop)

        vmax = 0.5 * (ub - lb)
        self.velocity = np.random.uniform(-vmax, vmax, (pop_size, dim))

        self.pbest = self.pop.copy()
        self.pbest_obj = self.obj.copy()

        # MAEPSO 参数
        self.M = 5# 【创新点2】多尺度竞争变异 (M=5)
        self.sigma = np.ones((pop_size, self.M)) * 0.5 * np.mean(ub - lb)
        self.T = np.zeros(pop_size, dtype=int)
        self.T_max = 5
        self.range_avg = np.mean(ub - lb)

        self.c1, self.c2 = 1.2, 1.2
        self.w_max, self.w_min = 0.8, 0.4

        self.PA = [self.pop[i:i + 1].copy() for i in range(pop_size)]
        self.PA_obj = [self.obj[i:i + 1].copy() for i in range(pop_size)]

    def update_velocity(self, gbest, iter_num):
        w = self.w_max - (self.w_max - self.w_min) * iter_num / self.max_iter

        for i in range(self.pop_size):
            if gbest is not None and len(gbest) > 0:
                guide = gbest[np.random.randint(len(gbest))]
            else:
                guide = self.pbest[i]

            self.velocity[i] = w * self.velocity[i] + \
                               self.c1 * np.random.rand(self.dim) * (self.pbest[i] - self.pop[i]) + \
                               self.c2 * np.random.rand(self.dim) * (guide - self.pop[i])

            vmax = 0.5 * (self.ub - self.lb)
            self.velocity[i] = np.clip(self.velocity[i], -vmax, vmax)

    def escape_mutation(self, iter_num):
        # 动态逃逸阈值：随迭代次数递减
        escape_threshold = 0.02 * self.range_avg * (1 - iter_num / self.max_iter)

        for i in range(self.pop_size):
            vel_norm = np.linalg.norm(self.velocity[i])

            if vel_norm < escape_threshold:
                self.T[i] += 1
                if self.T[i] >= self.T_max:
                    best_sigma_idx = 0
                    best_sum_obj = np.inf
                    best_new_pos = self.pop[i].copy()

                    for m in range(self.M):# 尝试 5 种不同尺度 多尺度竞争变异 (M=5)
                        temp_pos = self.pbest[i] + self.sigma[i, m] * np.random.randn(self.dim)
                        temp_pos = np.clip(temp_pos, self.lb, self.ub)
                        temp_obj = cal_obj_MMF1(temp_pos.reshape(1, -1))[0]

                        if np.sum(temp_obj) < best_sum_obj:# 择优保留：哪个尺度效果好，就用哪个
                            best_sum_obj = np.sum(temp_obj)
                            best_sigma_idx = m
                            best_new_pos = temp_pos

                    self.pop[i] = best_new_pos # 应用最佳尺度并自适应调整 sigma
                    self.T[i] = 0
                    self.sigma[i, best_sigma_idx] *= 0.95
                    for m in range(self.M):
                        if m != best_sigma_idx:
                            self.sigma[i, m] *= 1.05
            else:
                self.pop[i] += self.velocity[i]
                self.pop[i] = np.clip(self.pop[i], self.lb, self.ub)

    def update_archive(self):
        new_obj = cal_obj_MMF1(self.pop)

        for i in range(self.pop_size):
            combined_pos = np.vstack((self.PA[i], self.pop[i:i + 1]))
            combined_obj = np.vstack((self.PA_obj[i], new_obj[i:i + 1]))

            rank, _ = fast_nd_sort(combined_obj)
            non_dom_idx = np.where(rank == 1)[0]

            if len(non_dom_idx) > 0:
                self.PA[i] = combined_pos[non_dom_idx]
                self.PA_obj[i] = combined_obj[non_dom_idx]

            if len(self.PA[i]) > 10:
                scd = special_crowding_distance(self.PA[i], self.PA_obj[i], {1: list(range(len(self.PA[i])))})
                sorted_idx = np.argsort(-scd)[:10]
                self.PA[i] = self.PA[i][sorted_idx]
                self.PA_obj[i] = self.PA_obj[i][sorted_idx]

            if len(self.PA[i]) > 0:
                best_idx = np.argmin(np.sum(self.PA_obj[i], axis=1))
                self.pbest[i] = self.PA[i][best_idx]
                self.pbest_obj[i] = self.PA_obj[i][best_idx]

    def optimize_step(self, gbest, iter_num):
        self.update_velocity(gbest, iter_num)
        self.escape_mutation(iter_num)
        self.update_archive()

        all_pos = np.vstack(self.PA) if len(self.PA) > 0 else self.pop
        all_obj = np.vstack(self.PA_obj) if len(self.PA_obj) > 0 else self.obj
        return all_pos, all_obj


# ============================================================================
# 5. 多种群主算法
# ============================================================================

class MSMOMAEPSO:
    #  创新点1 初始化多个独立子群，实现并行搜索
    def __init__(self, dim, pop_size_per_swarm, num_swarms, max_iter, lb, ub):
        self.dim = dim
        self.pop_size_per_swarm = pop_size_per_swarm
        self.num_swarms = num_swarms
        self.max_iter = max_iter
        self.lb = lb
        self.ub = ub

        self.swarms = [SingleSwarm(dim, pop_size_per_swarm, max_iter, lb, ub, i)
                       for i in range(num_swarms)]

        self.global_archive = None # 全局外部存档
        self.global_archive_obj = None
        self.hv_history = []

    def update_global_archive(self):
        all_pos = []
        all_obj = []

        for swarm in self.swarms:
            for pa, pa_obj in zip(swarm.PA, swarm.PA_obj):
                if len(pa) > 0:
                    all_pos.append(pa)
                    all_obj.append(pa_obj)

        if len(all_pos) == 0:
            return

        combined_pos = np.vstack(all_pos)
        combined_obj = np.vstack(all_obj)

        if len(combined_pos) > 1:
            unique_idx = np.unique(combined_pos, axis=0, return_index=True)[1]
            combined_pos = combined_pos[unique_idx]
            combined_obj = combined_obj[unique_idx]

        rank, fronts = fast_nd_sort(combined_obj)

        if len(rank) == 0:
            return

        scd = special_crowding_distance(combined_pos, combined_obj, fronts)
        sorted_idx = np.lexsort((-scd, rank))

        max_archive_size = 800
        if len(sorted_idx) > max_archive_size:
            sorted_idx = sorted_idx[:max_archive_size]

        self.global_archive = combined_pos[sorted_idx]
        self.global_archive_obj = combined_obj[sorted_idx]

    def migration(self, iter_num):
        if iter_num % 50 != 0 or iter_num == 0: # 每 50 代执行一次迁移
            return
        if self.global_archive is None or len(self.global_archive) == 0:
            return
        # 创新点4 精英替换最差策略
        # 1. 找出当前子群最差的粒子 (目标值和最大)
        # 2. 从全局存档随机选取一个精英解
        # 3. 执行替换，实现信息共享
        for swarm in self.swarms:
            worst_idx = np.argmax(np.sum(swarm.obj, axis=1))
            elite_idx = np.random.randint(len(self.global_archive))
            swarm.pop[worst_idx] = self.global_archive[elite_idx].copy()
            swarm.obj[worst_idx] = cal_obj_MMF1(swarm.pop[worst_idx:worst_idx + 1])[0]

    def run(self, verbose=True):
        if verbose:
            print("=" * 60)
            print("MS-MO-MAEPSO 算法启动 (MacOS Optimized)")
            print(f"子群数量：{self.num_swarms}, 每群粒子数：{self.pop_size_per_swarm}")
            print(f"迭代次数：{self.max_iter}, 维度：{self.dim}")
            print("=" * 60)

        for iter_num in range(self.max_iter):
            # 每个子群独立进化，互不干扰
            for swarm in self.swarms:
                swarm.optimize_step(self.global_archive, iter_num)

            self.update_global_archive() # 汇总所有子群的非支配解更新全局存档
            self.migration(iter_num)# 定期执行种群迁移，避免子群同质化

            if self.global_archive is not None:
                self.hv_history.append(len(self.global_archive))
            else:
                self.hv_history.append(0)

            if verbose and (iter_num + 1) % 20 == 0:
                n_solutions = len(self.global_archive) if self.global_archive is not None else 0
                print(f"Iter {iter_num + 1:3d}/{self.max_iter} | 非支配解数：{n_solutions:3d}")

        if verbose:
            print("=" * 60)
            print("算法完成!")
            print(f"最终非支配解数量：{len(self.global_archive) if self.global_archive is not None else 0}")
            print("=" * 60)

        return self.global_archive, self.global_archive_obj


# ============================================================================
# 6. 可视化函数 (MacOS 字体修复)
# ============================================================================

def plot_results(archive, archive_obj, true_pf=None):
    if archive is None or len(archive) == 0:
        print("⚠️ 警告：没有有效的解可以绘制")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Pareto 前沿
    ax1 = axes[0]
    ax1.scatter(archive_obj[:, 0], archive_obj[:, 1], c='navy', s=40,
                label='MS-MO-MAEPSO', alpha=0.7, edgecolors='white')
    if true_pf is not None:
        ax1.plot(true_pf[:, 0], true_pf[:, 1], 'r--', linewidth=2, label='True Pareto Front')


    ax1.set_xlabel('Objective f1', fontsize=12, fontname='Arial Unicode MS')
    ax1.set_ylabel('Objective f2', fontsize=12, fontname='Arial Unicode MS')
    ax1.set_title('Pareto Front (Objective Space)', fontsize=14, fontname='Arial Unicode MS')
    ax1.legend(prop={'family': 'Arial Unicode MS', 'size': 10})
    ax1.grid(alpha=0.3)

    # 决策空间
    ax2 = axes[1]
    ax2.scatter(archive[:, 0], archive[:, 1], c='darkgreen', s=40,
                label='Pareto Set', alpha=0.7, edgecolors='white')
    ax2.set_xlabel('Decision x1', fontsize=12, fontname='Arial Unicode MS')
    ax2.set_ylabel('Decision x2', fontsize=12, fontname='Arial Unicode MS')
    ax2.set_title('Pareto Set (Decision Space)', fontsize=14, fontname='Arial Unicode MS')
    ax2.legend(prop={'family': 'Arial Unicode MS', 'size': 10})
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('pareto_front.png', dpi=300, bbox_inches='tight')
    print("✅ 图片已保存：pareto_front.png")
    plt.show()


def plot_convergence(hv_history):
    if len(hv_history) == 0:
        print("⚠️ 警告：没有历史数据可以绘制")
        return

    plt.figure(figsize=(8, 5))
    plt.plot(hv_history, 'b-', linewidth=2, marker='o', markersize=3)
    plt.xlabel('Iterations', fontsize=12, fontname='Arial Unicode MS')
    plt.ylabel('Num. of Solutions', fontsize=12, fontname='Arial Unicode MS')
    plt.title('Convergence Curve', fontsize=14, fontname='Arial Unicode MS')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('convergence.png', dpi=300, bbox_inches='tight')
    print("✅ 图片已保存：convergence.png")
    plt.show()


# ============================================================================
# 7. 主函数
# ============================================================================

if __name__ == "__main__":
    np.random.seed(42)

    DIM = 2
    POP_PER_SWARM = 30
    NUM_SWARMS = 3
    MAX_ITER = 150
    LB = np.array([1.0, -1.0])
    UB = np.array([3.0, 1.0])

    algorithm = MSMOMAEPSO(DIM, POP_PER_SWARM, NUM_SWARMS, MAX_ITER, LB, UB)
    archive, archive_obj = algorithm.run(verbose=True)

    # 真实 Pareto 前沿
    true_pf_x1 = np.linspace(1, 3, 100)
    true_pf_f1 = np.abs(true_pf_x1 - 2)
    true_pf_f2 = 1 - np.sqrt(true_pf_f1)
    true_pf = np.column_stack((true_pf_f1, true_pf_f2))

    plot_results(archive, archive_obj, true_pf)
    plot_convergence(algorithm.hv_history)

    print("\n" + "=" * 60)
    print("实验结果统计")
    print("=" * 60)
    if archive is not None and len(archive) > 0:
        print(f"非支配解数量：{len(archive)}")
        print(f"f1 范围：[{np.min(archive_obj[:, 0]):.4f}, {np.max(archive_obj[:, 0]):.4f}]")
        print(f"f2 范围：[{np.min(archive_obj[:, 1]):.4f}, {np.max(archive_obj[:, 1]):.4f}]")
    else:
        print("⚠️ 未获得有效解")
    print("=" * 60)


