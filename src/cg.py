import numpy as np
from binary import *


# --- Toy Dataset (4 samples, 2 features + 1 bias column) ---
# X = np.array([
#     [1.0, 2.0, 1.0],
#     [-1.0, 0.5, 1.0],
#     [0.2, -1.5, 1.0],
#     [2.0, 1.0, 1.0]
# ])
# y = np.array([1.0, 0.0, 0.0, 1.0])
# w = np.array([0.5, -0.5, 0.0])  # bias weight starts at 0.0
# lam = 1.0

# bin = BinaryObjective(X, y, lam)

# --- Inner CG + Backtracking Line Search + Outer Newton-CG ---
def conjugate_gradient(obj, curvature, grad_rhs, cg_tol=1e-4, max_cg_iters=50):
    v_sol = np.zeros_like(grad_rhs)
    r = grad_rhs.copy()          # starts as -g
    d = r.copy()                 # initial search direction
    rs_old = np.dot(r, r)

    iters_used = 0
    rhs_norm = np.linalg.norm(grad_rhs)
    if rhs_norm == 0.0:
        return v_sol, iters_used

    for k in range(max_cg_iters):
        iters_used = k + 1

        hd = obj.hessian_vector_product(d, curvature)

        d_hd = np.dot(d, hd)
        if d_hd <= 0.0:
            if k == 0:
                v_sol = grad_rhs.copy()
            break

        alpha_cg = rs_old / d_hd
        v_sol = v_sol + alpha_cg * d
        r = r - alpha_cg * hd
        rs_new = np.dot(r, r)

        if np.sqrt(rs_new) <= cg_tol * rhs_norm:
            break

        beta = rs_new / rs_old
        d = r + beta * d
        rs_old = rs_new

    return v_sol, iters_used


def backtracking_line_search(obj, w, loss_curr, g, v, alpha_init=1.0, rho=0.5, c1=1e-4, max_ls_iters=25):
    alpha = alpha_init
    slope = np.dot(g, v)

    for _ in range(max_ls_iters):
        loss_try = obj.objective(w + alpha * v)
        if loss_try <= loss_curr + c1 * alpha * slope:
            return alpha, loss_try
        alpha *= rho

    return alpha, obj.objective(w + alpha * v)


def newton_cg(w_init, obj, max_iter=200, tol=1e-6, cg_tol=1e-4, max_cg_iters=50):
    w = w_init.astype(float).copy()
    total_cg_iters = 0

    initial_gradient, _ = obj.gradient_and_curvature(w)
    initial_gradient_norm = np.linalg.norm(initial_gradient)
    gradient_scale = max(1.0, initial_gradient_norm)

    for t in range(max_iter):
        loss = obj.objective(w)
        g, curvature = obj.gradient_and_curvature(w)
        grad_norm = np.linalg.norm(g)

        print(f"Outer {t}: loss = {loss:.6f}, ||g|| = {grad_norm:.6e}")

        if grad_norm <= tol * gradient_scale:
            print("Converged.")
            break

        v, cg_iters = conjugate_gradient(obj, curvature, -g, cg_tol=cg_tol, max_cg_iters=max_cg_iters)
        total_cg_iters += cg_iters

        # Safeguard: ensure search direction points downhill
        if np.dot(g, v) >= 0.0:
            v = -g

        alpha, _ = backtracking_line_search(obj, w, loss, g, v)
        w = w + alpha * v

    stats = {
        "outer_iters": t + 1,
        "total_cg_iters": total_cg_iters,
        "n_obj": obj.n_obj,
        "n_grad": obj.n_grad,
        "n_hvp": obj.n_hvp,
    }
    return w, stats


# bin_obj = BinaryObjective(X, y, lam, activation=SIGMOID)
# w_opt, stats = newton_cg(w, bin_obj)
# print("Optimized w:", np.round(w_opt, 6))
# print("Counters:", stats)


# #Some of this file will just be me (Alex) \
# # coming to terms with the other parts \
# # of the project as well.

# #Super Tiny Dataset: 4 samples, 2 features, 1 bias column. 4x3

# #Samples/Data
# X = np.array([
#     [1.0, 2.0, 1.0],
#     [-1.0, 0.5, 1.0],
#     [0.2, -1.5, 1.0],
#     [2.0, 1.0, 1.0]
# ])
# #Labels
# y = np.array([1.0, 0.0, 0.0, 1.0])

# #Weights - 2 features, so 2 weights + bias.
# #Bias weight should be 0.
# w = np.array([0.5, -0.5, 0.0])

# #Squishify between [0,1]
# def sigmoid(u):
#     # -abs(u) is <= 0
#     e = np.exp(-np.abs(u))
#     return np.where(u >= 0.0, 1.0/(1.0 + e), e / (1.0 + e))

# def softplus(u):
#     #This is the integral of the sigmoid(u)
#     return np.maximum(u, 0.0) + np.log1p(np.exp(-np.abs(u)))

# u = X @ w
# p = sigmoid(u)
# print("Scores u:", u)
# print("Probs p:", p)

# def loss_fn(X, w, y, lam):
#     u = X @ w
#     data_loss = np.sum(softplus(u) - y * u)

#     # Don't add bias into penalty
#     w_without_bias = w[:-1]
#     reg_loss = 0.5 * lam * np.sum(w_without_bias ** 2)

#     return data_loss + reg_loss

# lam = 1.0
# print("Loss (lam=0.0):", loss_fn(X, w, y, 0.0))
# print("Loss (lam=1.0):", loss_fn(X, w, y, lam))

# def binary_log_grad(X, w, y, lam):
#     u = X @ w
#     z = sigmoid(u)

#     residual = z - y
#     grad = X.T @ residual

#     # for i in range(len(grad)-1):
#         # grad[i] += lam * w[i]

#     grad[:-1] += (lam * (w[:-1])) # 3 x 1
#     return grad

# g = binary_log_grad(X, w, y, lam)
# print("Gradient g:", g)

# def binary_log_hvp(X, w, v, lam):
#     u = X @ w # 4 x 1
#     z = sigmoid(u) # 4 x 1

#     #Curvature per sample: z * (1-z)
#     s = z * (1- z) # 4 x 1

#     # Project vector v and weight it by per sample curvature.
#     Xv = s * (X @ v) # 4 x 1

#     # Put back into label space.
#     hvp = X.T @ Xv # 3 x 4 @ 4 x 1 = 3 x 1

#     # Add regulatization
#     hvp[:-1] += lam * v[:-1]

#     return hvp

# v_test = -g
# hv = binary_log_hvp(X, w, v_test, lam)
# print("HVP:", hv)

# def conjugate_gradient(hvp_fn, X, w, y, lam, grad_rhs, cg_tol=1e-4, max_cg_iters=50):
#     v_sol = np.zeros_like(grad_rhs)
#     r = grad_rhs.copy() #initially -gradient 3 x 1
#     d = r.copy() #search direction, 3 x 1
#     rs_old = np.dot(r,r) # r^tr

#     hvp_count = 0
#     iters_used = 0

#     #Check the length of the gradient.
#     rhs_norm = np.linalg.norm(grad_rhs)
#     if rhs_norm == 0.0:
#         return v_sol, iters_used, hvp_count

#     for k in range(max_cg_iters):
#         iters_used += 1

#         #Find H * d via hvp
#         Hd = hvp_fn(X, w, d, lam)
#         hvp_count += 1

#         # Find how steep Hd is from d
#         dHd = np.dot(d,Hd)
#         if dHd <= 0.0:
#             if k == 0:
#                 v_sol = grad_rhs.copy()
#             break

#         # This is the derivative of the quadratic 1/2 * v^THv - b^Tv
#         alpha_cg = rs_old / dHd
#         # This is some multiple of d that makes the derivative 0 
#         # in the d direction.

#         #Literally 0 + alpha_cg * d to start.
#         v_sol = v_sol + alpha_cg * d
#         r = r - alpha_cg * Hd
#         rs_new = np.dot(r,r)

#         # Check if we can stop
#         if np.sqrt(rs_new <= cg_tol * rhs_norm):
#             break

#         #Get new direction and update
#         beta = rs_new/rs_old
#         d = r + beta * d
#         rs_old = rs_new

#     return v_sol, iters_used, hvp_count




# def newton_cg_outer_demo(w_init, obj_fn, grad_fn, hvp_fn, X, y, lam, max_iter=10, tol=1e-6, cg_tol = 1e-4, max_cg_iters=50):
#     w = w_init.copy()

#     total_obj_evals = 0
#     total_grad_evals = 0
#     total_hvp_evals = 0
#     total_cg_iters = 0

#     for t in range(max_iter):
#         loss = obj_fn(X, w, y, lam) # Number (floating point)
#         total_obj_evals += 1
#         g = grad_fn(X, w, y, lam) # 3 x 1
#         total_grad_evals += 1

#         grad_norm = np.linalg.norm(g)

#         print(f"Outer {t}: loss = {loss:.6f}, ||g|| = {grad_norm:.6e}")

#         # 1. Outer stopping rule: gradient is tiny enough
#         if grad_norm < tol:
#             print("Converged.")
#             break

#         # 2. Solve H * v = -g
#         # (We will replace this with real Conjugate Gradient next!)
#         v, cg_iters, cg_hvps = conjugate_gradient(
#             hvp_fn, X, w, y, lam, -g, cg_tol=cg_tol, max_cg_iters=max_cg_iters
#         )
#         total_cg_iters += cg_iters
#         total_hvp_evals += cg_hvps

#         if np.dot(v, g) >= 0.0:
#             v = -g

#         # 3. Placeholder step size alpha (line search comes shortly)
#         alpha = 0.1

#         # 4. Update weights
#         w = w + alpha * v

#     return w

# newton_cg_outer_demo(w, loss_fn ,binary_log_grad, binary_log_hvp, X, y, lam)
# d = -g
# print(np.dot(d, binary_log_hvp(X, w, -g, lam)))