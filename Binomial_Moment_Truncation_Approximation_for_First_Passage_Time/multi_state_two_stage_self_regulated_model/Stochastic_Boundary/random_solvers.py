"""随机阈值的路径模拟与二项反演坐标下的 Galerkin 方程。"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import block_diag, diags, eye, kron
from binomial_moments import build_operator


def sample_hits(model, boundary, horizon, paths, dt, seed):
    """分子反应使用 SSA；随机阈值按时间步演化并检查首达。"""
    if horizon <= 0 or paths < 1 or dt <= 0:
        raise ValueError("horizon, paths and dt must be positive")
    rng = np.random.default_rng(seed)
    promoter, m0, n0 = model.initial
    state = (np.full(paths, promoter, dtype=int) if np.ndim(promoter) == 0
             else rng.choice(model.states, size=paths, p=promoter))
    m, n = np.full(paths, m0, dtype=int), np.full(paths, n0, dtype=int)
    x = boundary.initial(rng, paths)
    time, hits = np.zeros(paths), np.full(paths, np.inf)
    hits[boundary.g(m, n, x) >= 0] = 0
    active = np.flatnonzero(np.isinf(hits))
    while active.size:
        rates = np.asarray(model.rates(state[active], m[active], n[active]), dtype=float)
        if rates.shape != (active.size, model.states + 4) or not np.all(np.isfinite(rates) & (rates >= 0)):
            raise ValueError("Invalid molecular rates")
        cumulative = rates.cumsum(axis=1)
        total = cumulative[:, -1]
        scale = np.divide(1., total, out=np.full_like(total, np.inf), where=total > 0)
        waiting = rng.exponential(scale)
        elapsed = np.minimum(np.minimum(waiting, dt), horizon - time[active])
        x[active] = boundary.advance(x[active], elapsed, rng)
        time[active] += elapsed
        reached = boundary.g(m[active], n[active], x[active]) >= 0
        hits[active[reached]] = time[active[reached]]
        reacting = (waiting <= elapsed) & ~reached
        indices = active[reacting]
        uniform = rng.random(indices.size) * total[reacting]
        event = (cumulative[reacting] <= uniform[:, None]).sum(axis=1)
        switch = event < model.states
        state[indices[switch]] = event[switch]
        m[indices] += (event == model.states).astype(int) - (event == model.states + 2)
        n[indices] += (event == model.states + 1).astype(int) - (event == model.states + 3)
        reached = boundary.g(m[indices], n[indices], x[indices]) >= 0
        hits[indices[reached]] = time[indices[reached]]
        active = active[np.isinf(hits[active]) & (time[active] < horizon)]
    return np.sort(hits)


# def solve_moments(model, boundary, times, gamma, L, K, N, quadrature=96):
#     """R.3 + R.17 的有限基展开；分子顶部修正复用原 build_operator。"""
#     if gamma <= 0 or N < 1 or quadrature < N:
#         raise ValueError("Require gamma > 0 and quadrature >= N >= 1")
#     Q, m, n, initial = build_operator(model.rates, model.states, model.initial, L, K)
#     x, weights, phi, eigenvalues = boundary.basis(N, quadrature)
#     g = boundary.g(m[:, None], n[:, None], x[None, :])
#     potential = gamma * np.exp(gamma * g / (1 + np.abs(g)) + (m[:, None] + n[:, None]) / gamma)
#     killing = np.einsum('qa,cq,qb,q->cab', phi, potential, phi, weights)
#     operator = (kron(Q, eye(N)) - kron(eye(len(m)), diags(eigenvalues))
#                 - block_diag(killing)).tocsc()
#     z0 = np.zeros((len(m), N))
#     z0[:, 0] = initial
#     solution = solve_ivp(lambda t, z: operator @ z, (times[0], times[-1]),
#                          z0.ravel(), t_eval=times, method='BDF', jac=operator,
#                          rtol=2e-8, atol=1e-11)
#     if not solution.success:
#         raise RuntimeError(solution.message)
#     z = solution.y.reshape(len(m), N, len(times))
#     survival = z[:, 0].sum(axis=0)
#     density = np.einsum('cb,cbt->t', killing[:, 0, :], z)
#     valid = bool(np.isfinite(survival).all() and np.isfinite(density).all()
#                  and survival.min() >= -1e-5 and survival.max() <= 1 + 1e-5
#                  and np.diff(survival).max() <= 1e-5 and density.min() >= -1e-5)
#     return survival, density, valid

def solve_moments(model, boundary, times, gamma, L, K, N, quadrature=96, *,
                  criterion=None):
    """求解式 (R.26a)。criterion 可传入显含时间的 g(t, m, n, x)。"""
    if gamma <= 0 or N < 1 or quadrature < N:
        raise ValueError("Require gamma > 0 and quadrature >= N >= 1")

    Q, m, n, initial = build_operator(
        model.rates, model.states, model.initial, L, K
    )


    x, weights, phi, eigenvalues = boundary.basis(N, quadrature)
    m_grid, n_grid, x_grid = m[:, None], n[:, None], x[None, :]

    # 分子反应和随机边界自身的演化。
    base = (
        kron(Q, eye(N))
        - kron(eye(len(m)), diags(eigenvalues))
    ).tocsc()

    # 按当前时间计算式 (R.26a) 中的杀死矩阵 K_mn(t)。
    def killing_at(t):
        if criterion is None:
            values = boundary.g(t=t, m=m_grid, n=n_grid, x=x_grid)
        else:
            values = criterion(t, m_grid, n_grid, x_grid)

        g = np.broadcast_to(values, (len(m), len(x)))
        potential = gamma * np.exp(
            gamma * g / (1 + np.abs(g)) + (m_grid + n_grid) / gamma
        )
        return np.einsum('qa,cq,qb,q->cab', phi, potential, phi, weights)

    def rhs(t, state):
        coefficients = state.reshape(len(m), N)
        loss = np.einsum('cab,cb->ca', killing_at(t), coefficients)
        return base @ state - loss.ravel()

    def jacobian(t, _state):
        return base - block_diag(killing_at(t), format='csc')

    z0 = np.zeros((len(m), N))
    z0[:, 0] = initial

    solution = solve_ivp(
        rhs, (times[0], times[-1]), z0.ravel(),
        t_eval=times, method='BDF', jac=jacobian, rtol=2e-8, atol=1e-11,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    z = solution.y.reshape(len(m), N, len(times))
    survival = z[:, 0, :].sum(axis=0)
    density = np.array([
        np.sum(killing_at(t)[:, 0, :] * z[:, :, j])
        for j, t in enumerate(times)
    ])

    valid = bool(
        np.isfinite(survival).all()
        and np.isfinite(density).all()
        and survival.min() >= -1e-5
        and survival.max() <= 1 + 1e-5
        and np.all(np.diff(survival) <= 1e-5)
        and density.min() >= -1e-5
    )
    return survival, density, valid

#################################################################################
################################################################################

from binomial_moments import soft_rate

def _radau_discrete(Q, G, killing, z0, times):
    from scipy.signal import residue
    from scipy.sparse.linalg import LinearOperator, gmres, splu

    times = np.asarray(times, dtype=float)
    dt = times[1] - times[0]

    if dt <= 0 or not np.allclose(
        np.diff(times), dt, rtol=1e-10, atol=1e-13
    ):
        raise ValueError('Require uniform time grid')

    M, N = z0.shape

    A = (
        kron(eye(N), Q)
        + kron(G, eye(M))
        - diags(killing.T.ravel())
    ).tocsc()

    I = eye(M * N, format='csc')

    lower = dt * G.diagonal(-1)
    pure_birth = not np.any(G.diagonal(1))

    r, p, _ = residue(
        [3., 24., 60.],
        [-1., 9., -36., 60.]
    )

    ir = np.flatnonzero(np.abs(p.imag) < 1e-12)[0]
    ic = np.flatnonzero(p.imag > 0)[0]

    def make_solver(pole):

        B = (dt * A - pole * I).tocsc()

        factors = [
            splu(
                B[j*M:(j+1)*M, j*M:(j+1)*M],
                permc_spec='MMD_AT_PLUS_A'
            )
            for j in range(N)
        ]

        def forward(v):
            v = v.reshape(N, M)
            out = np.empty_like(v)

            for j in range(N):
                rhs = (
                    v[j] if j == 0
                    else v[j] - lower[j-1] * out[j-1]
                )

                out[j] = factors[j].solve(rhs)

            return out.ravel()

        P = LinearOperator(
            B.shape, matvec=forward, dtype=B.dtype
        )

        def solve(v):

            v = np.asarray(v, dtype=B.dtype)

            if pure_birth:
                return forward(v)

            u, info = gmres(
                B, v, M=P,
                rtol=1e-10, atol=1e-12,
                restart=20, maxiter=30
            )

            if info != 0:
                raise RuntimeError(
                    f'GMRES failed: info={info}'
                )

            return u

        return solve

    print('Radau: factoring real blocks...', flush=True)
    real_solve = make_solver(p[ir].real)

    print('Radau: factoring complex blocks...', flush=True)
    complex_solve = make_solver(p[ic])

    y = z0.T.ravel().copy()

    z = np.empty((M, N, len(times)), dtype=float)
    z[:, :, 0] = z0

    for j in range(1, len(times)):

        y = (
            r[ir].real * real_solve(y)
            + 2 * np.real(r[ic] * complex_solve(y))
        )

        if not np.isfinite(y).all():
            raise FloatingPointError('Nonfinite Radau state')

        z[:, :, j] = y.reshape(N, M).T

        if j % 20 == 0 or j == len(times)-1:
            print(
                f'Radau: {j}/{len(times)-1}, t={times[j]:g}',
                flush=True
            )

    return z


from math import comb
from scipy.integrate import BDF
from scipy.sparse.linalg import spilu, gmres, LinearOperator

def solve_moments_discrete(
        model, boundary, times, gamma, L, K, N, *,
        criterion=None):
    """第九章第三节：离散状态截断数值方程。"""

    # 1. 检查输入参数
    times = np.asarray(times, dtype=float)

    if (times.ndim != 1 or times.size < 2
            or times[0] != 0
            or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError(
            'times must increase strictly from zero'
        )

    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('gamma must be finite and positive')

    # 2. 构造边界生成矩阵 G_N
    G = boundary.generator(N)

    # 3. 复用原来的分子反应矩阵 Q
    Q, m, n, initial = build_operator(
        model.rates,
        model.states,
        model.initial,
        L, K
    )

    M = len(m)
    x = np.arange(N)

    m_grid = m[:, None]
    n_grid = n[:, None]
    x_grid = x[None, :]

    # 4. 分子反应项与随机边界演化项
    base = (
        kron(Q, eye(N))
        + kron(eye(M), G)
    ).tocsc()

    # 5. 计算各联合坐标上的软杀死率
    def killing_at(t):

        def g(t, m, n):
            values = (
                boundary.g(m, n, x_grid)
                if criterion is None
                else criterion(t, m, n, x_grid)
            )

            return np.broadcast_to(values, (M, N))

        return soft_rate(
            t, m_grid, n_grid, gamma, g
        )

    # 6. 第九章第三节的完整微分方程
    def rhs(t, state):
        return (
            base @ state
            - killing_at(t).ravel() * state
        )

    # 7. Jacobian 矩阵
    def jacobian(t, _state):
        return base - diags(
            killing_at(t).ravel(),
            format='csc'
        )

    # 8. 构造联合初始系数
    p_beta = boundary.initial_mass(N)

    z0 = initial[:, None] * p_beta[None, :]

    # 9. 求解有限维常微分方程组
    # solution = solve_ivp(
    #     rhs,
    #     (times[0], times[-1]),
    #     z0.ravel(),
    #     t_eval=times,
    #     method='BDF',
    #     jac=jacobian,
    #     rtol=2e-8,
    #     atol=1e-11
    # )

    # if not solution.success:
    #     raise RuntimeError(solution.message)

    # # 10. 恢复联合坐标，计算生存概率
    # z = solution.y.reshape(M, N, len(times))

    # 9. 求解有限维常微分方程组
    # if criterion is None and np.allclose(
    #         np.diff(times), times[1] - times[0],
    #         rtol=1e-10, atol=1e-13):

    #     z = _radau_discrete(
    #         Q, G, killing_at(0.), z0, times
    #     )

    if criterion is None and N > 1 and G[1, 0] > 0:

        A = (
            kron(eye(N), Q)
            + kron(G, eye(M))
            - diags(killing_at(0.).T.ravel())
        ).tocsc()

        coupling = kron(
            G - diags(G.diagonal()), eye(M), format='csc'
        )

        w = np.tile(
            1. / (
                np.array([comb(L+1, int(i)) for i in m], float)
                * np.array([comb(K+1, int(i)) for i in n], float)
            ), N
        )

        class SparseBDF(BDF):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)

                def lu(B):
                    self.nlu += 1
                    c = -B[M, 0] / G[1, 0]

                    C = (B + c * coupling).tocoo()
                    C.data *= w[C.row] / w[C.col]

                    P = spilu(
                        C.tocsc(), drop_tol=1e-3,
                        fill_factor=5,
                        permc_spec='MMD_AT_PLUS_A',
                        diag_pivot_thresh=0.
                    )

                    return B, LinearOperator(
                        B.shape,
                        matvec=lambda v: P.solve(w*v)/w,
                        dtype=B.dtype
                    )

                def solve_lu(LU, b):
                    B, P = LU
                    u, info = gmres(
                        B, b, M=P,
                        rtol=1e-10, atol=1e-14,
                        restart=30, maxiter=10
                    )
                    if info != 0:
                        raise RuntimeError(f'GMRES failed: {info}')
                    return u

                self.lu = lu
                self.solve_lu = solve_lu

        solution = solve_ivp(
            lambda t, y: A @ y,
            (times[0], times[-1]),
            z0.T.ravel(),
            t_eval=times,
            method=SparseBDF,
            jac=A,
            rtol=2e-8,
            atol=1e-11,
            first_step=min(.005, times[-1])
        )

        if not solution.success:
            raise RuntimeError(solution.message)

        z = solution.y.reshape(N, M, len(times)).transpose(1, 0, 2)

    else:
        solution = solve_ivp(
            rhs,
            (times[0], times[-1]),
            z0.ravel(),
            t_eval=times,
            method='BDF',
            jac=jacobian,
            rtol=2e-8,
            atol=1e-11
        )

        if not solution.success:
            raise RuntimeError(solution.message)

        z = solution.y.reshape(M, N, len(times))

    survival = z.sum(axis=(0, 1))

    # 11. 计算边界截断造成的质量流失速率
    exit_rates = -np.asarray(
        G.sum(axis=0)
    ).ravel()

    # 12. 计算有限截断生存概率的负导数
    density = np.array([
        np.sum(
            (killing_at(t) + exit_rates[None, :])
            * z[:, :, j]
        )
        for j, t in enumerate(times)
    ])

    # 13. 检查数值结果的有效性
    valid = bool(
        np.isfinite(survival).all()
        and np.isfinite(density).all()
        and survival.min() >= -1e-5
        and survival.max() <= 1 + 1e-5
        and np.all(np.diff(survival) <= 1e-5)
        and density.min() >= -1e-5
    )

    return survival, density, valid


def sample_hits_discrete(
        model, boundary, horizon, paths, seed):
    """离散随机边界的联合 Gillespie SSA。"""

    if (not np.isfinite(horizon)
            or horizon <= 0 or paths < 1):
        raise ValueError(
            'horizon and paths must be positive'
        )

    rng = np.random.default_rng(seed)

    # 1. 初始化联合过程
    promoter, m0, n0 = model.initial

    s = (
        np.full(paths, promoter, dtype=int)
        if np.ndim(promoter) == 0
        else rng.choice(
            model.states, size=paths, p=promoter
        )
    )

    m = np.full(paths, m0, dtype=int)
    n = np.full(paths, n0, dtype=int)
    x = boundary.initial(rng, paths)

    t = np.zeros(paths)
    hits = np.full(paths, np.inf)

    # 2. 检查初始时刻是否已经首达
    hits[boundary.g(m, n, x) >= 0] = 0.

    active = np.flatnonzero(np.isinf(hits))
    d = model.states

    while active.size:

        # 3. 分子过程的事件速率
        mol = np.asarray(
            model.rates(
                s[active], m[active], n[active]
            ),
            dtype=float
        )

        # 4. 边界过程的事件速率
        b, death = boundary.rates(x[active])

        # 5. 合并全部事件
        rates = np.column_stack((mol, b, death))

        if (rates.shape != (active.size, d + 6)
                or not np.all(
                    np.isfinite(rates) & (rates >= 0)
                )):
            raise ValueError('Invalid joint rates')

        cumulative = rates.cumsum(axis=1)
        total = cumulative[:, -1]

        if not np.isfinite(total).all():
            raise ValueError('Invalid total jump rate')

        # 6. 生成下一次联合跳跃的等待时间
        scale = np.divide(
            1., total,
            out=np.full_like(total, np.inf),
            where=total > 0
        )

        waiting = rng.exponential(scale)

        event_time = t[active] + waiting

        keep = event_time <= horizon
        ids = active[keep]

        if ids.size == 0:
            break

        t[ids] = event_time[keep]

        # 7. 决定发生哪一种事件
        uniform = rng.random(ids.size) * total[keep]

        event = (
            cumulative[keep] <= uniform[:, None]
        ).sum(axis=1)

        # 8. 更新分子状态
        switch = event < d

        s[ids[switch]] = event[switch]

        m[ids] += (
            (event == d).astype(int)
            - (event == d + 2)
        )

        n[ids] += (
            (event == d + 1).astype(int)
            - (event == d + 3)
        )

        # 9. 更新随机边界状态
        x[ids] += (
            (event == d + 4).astype(int)
            - (event == d + 5)
        )

        # 10. 检查是否首达
        reached = boundary.g(
            m[ids], n[ids], x[ids]
        ) >= 0

        hits[ids[reached]] = t[ids[reached]]

        active = ids[
            ~reached & (t[ids] < horizon)
        ]

    return np.sort(hits)
