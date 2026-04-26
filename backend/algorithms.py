import numpy as np
from collections import Counter


# ─────────────────────────────────────────────
#  PART 1  —  Forward / Backward / Viterbi (numpy)
# ─────────────────────────────────────────────

def forward_algo(pi: np.ndarray, A: np.ndarray, B: np.ndarray,
                 N: int, T: int, O=None):
    if O is None:
        O = range(T)
    alpha = np.zeros((N, T))
    alpha[:, 0] = pi * B[:, O[0]]
    for t in range(1, T):
        alpha[:, t] = (A.T).dot(alpha[:, t - 1]) * B[:, O[t]]
    proba = float(np.sum(alpha[:, T - 1]))
    return proba, alpha.tolist()


def backward_algo(pi: np.ndarray, A: np.ndarray, B: np.ndarray,
                  N: int, T: int, O=None):
    if O is None:
        O = range(T)
    beta = np.zeros((N, T))
    beta[:, -1] = 1.0
    for t in range(T - 1, 0, -1):
        temp = beta[:, t] * B[:, O[t]]
        beta[:, t - 1] = A.dot(temp)
    proba = float(pi.dot(beta[:, 0] * B[:, O[0]]))
    return proba, beta.tolist()


def viterbi(pi: np.ndarray, A: np.ndarray, B: np.ndarray,
            N: int, T: int, O=None):
    if O is None:
        O = range(T)
    V = np.zeros((N, T))
    fi = np.zeros((N, T), dtype=int)
    V[:, 0] = pi * B[:, O[0]]
    fi[:, 0] = 0

    for t in range(1, T):
        for j in range(N):
            probs = V[:, t - 1] * A[:, j]
            fi[j, t] = int(np.argmax(probs))
            V[j, t] = float(np.max(probs)) * B[j, O[t]]

    best_last = int(np.argmax(V[:, T - 1]))
    best_prob = float(np.max(V[:, T - 1]))
    path = np.zeros(T, dtype=int)
    path[T - 1] = best_last
    for t in range(T - 2, -1, -1):
        path[t] = fi[path[t + 1], t + 1]
    return path.tolist(), best_prob, V.tolist()


# ─────────────────────────────────────────────
#  PART 1  —  "La petite brise la glace" corpus
# ─────────────────────────────────────────────

CORPUS = [
    (["la", "petite", "brise", "la", "glace"], ["DET", "NOUN", "VERB", "DET", "NOUN"]),
    (["la", "petite", "brise", "la", "glace"], ["DET", "ADJ", "NOUN", "PRON", "VERB"]),
]
TAGS = ["DET", "NOUN", "VERB", "ADJ", "PRON"]


def build_brise_hmm():
    """Compute pi, A, B from the 'petite brise' corpus."""
    tag2idx = {t: i for i, t in enumerate(TAGS)}
    n_tags = len(TAGS)

    # pi
    init_counts = Counter(seq[0] for _, seq in CORPUS)
    pi = np.array([init_counts.get(t, 0) / len(CORPUS) for t in TAGS])

    # A
    trans = np.zeros((n_tags, n_tags))
    for _, seq in CORPUS:
        for i in range(len(seq) - 1):
            trans[tag2idx[seq[i]], tag2idx[seq[i + 1]]] += 1
    row_sums = trans.sum(axis=1, keepdims=True)
    A = np.divide(trans, row_sums, where=row_sums != 0)

    # B – build vocabulary from corpus
    word_to_idx = {}
    idx_to_word = []
    tag_word = np.zeros((n_tags, 0))

    for tokens, seq in CORPUS:
        for word, tag in zip(tokens, seq):
            if word not in word_to_idx:
                word_to_idx[word] = len(word_to_idx)
                idx_to_word.append(word)
                tag_word = np.hstack([tag_word, np.zeros((n_tags, 1))])
            tag_word[tag2idx[tag], word_to_idx[word]] += 1

    row_sums_b = tag_word.sum(axis=1, keepdims=True)
    B = np.divide(tag_word, row_sums_b, where=row_sums_b != 0)

    return pi, A, B, TAGS, idx_to_word, word_to_idx


def run_brise_algorithms():
    """Run all Part-1 algorithms on the corpus and return structured results."""
    pi, A, B, tags, idx_to_word, word_to_idx = build_brise_hmm()

    # Build the full observation sequence (10 tokens)
    #O = []
    #for tokens, _ in CORPUS:
    #    O.extend([word_to_idx[w] for w in tokens])

    tokens_first, _ = CORPUS[0]
    O = [word_to_idx[w] for w in tokens_first]

    T_obs = len(O)
    N = len(tags)

    # Run algorithms
    fwd_p, alpha = forward_algo(pi, A, B, N, T_obs, O)
    bwd_p, beta  = backward_algo(pi, A, B, N, T_obs, O)
    path, best_prob, V = viterbi(pi, A, B, N, T_obs, O)

    # Posterior gamma (T_obs × N)
    alpha_np = np.array(alpha)   # (N, T_obs)
    beta_np  = np.array(beta)
    gamma = (alpha_np * beta_np / fwd_p).T.tolist()

    token_list = [idx_to_word[o] for o in O]
    best_tags  = [tags[p] for p in path]

    return {
        "tags": tags,
        "words": idx_to_word,        # unique vocabulary
        "tokens": token_list,        # actual 10‑token sequence
        "T_obs": T_obs,
        "pi": pi.tolist(),
        "A": A.tolist(),
        "B": B.tolist(),
        "N": N,
        "reference_tags": {
            "sentence_1": CORPUS[0][1],
            "sentence_2": CORPUS[1][1],
        },
        "forward":   {"proba": fwd_p,     "alpha": alpha},
        "backward":  {"proba": bwd_p,     "beta": beta},
        "viterbi":   {
            "path": path,
            "best_tags": best_tags,
            "best_prob": best_prob,
            "V": V,
        },
        "gamma": gamma,              # (T_obs × N) now
    }


# ─────────────────────────────────────────────
#  PART 2  —  Forward / Backward / Viterbi / Gamma (pure Python)
# ─────────────────────────────────────────────

def forward_algorithm_p2(O, pi, A, B):
    N = len(pi)
    T = len(O)
    alpha = [[0.0] * N for _ in range(T)]
    for i in range(N):
        alpha[0][i] = pi[i] * B[i][O[0]]
    for t in range(1, T):
        for j in range(N):
            alpha[t][j] = sum(alpha[t - 1][i] * A[i][j] for i in range(N)) * B[j][O[t]]
    P_O = sum(alpha[T - 1])
    return P_O, alpha


def backward_algorithm_p2(O, pi, A, B):
    N = len(pi)
    T = len(O)
    beta = [[0.0] * N for _ in range(T)]
    for i in range(N):
        beta[T - 1][i] = 1.0
    for t in range(T - 2, -1, -1):
        for i in range(N):
            beta[t][i] = sum(A[i][j] * B[j][O[t + 1]] * beta[t + 1][j] for j in range(N))
    P_O = sum(pi[i] * B[i][O[0]] * beta[0][i] for i in range(N))
    return P_O, beta


def viterbi_algorithm_p2(O, pi, A, B, state_names):
    N = len(pi)
    T = len(O)
    delta = [[0.0] * N for _ in range(T)]
    psi = [[0] * N for _ in range(T)]
    for i in range(N):
        delta[0][i] = pi[i] * B[i][O[0]]
    for t in range(1, T):
        for j in range(N):
            vals = [(delta[t - 1][i] * A[i][j], i) for i in range(N)]
            max_val, max_state = max(vals)
            delta[t][j] = max_val * B[j][O[t]]
            psi[t][j] = max_state
    P_max = max(delta[T - 1])
    q_T = delta[T - 1].index(P_max)
    path_idx = [0] * T
    path_idx[T - 1] = q_T
    for t in range(T - 2, -1, -1):
        path_idx[t] = psi[t + 1][path_idx[t + 1]]
    best_path = [state_names[i] for i in path_idx]
    return best_path, P_max, delta


def gamma_posterior(alpha, beta, P_O, state_names):
    T = len(alpha)
    N = len(alpha[0])
    result = []
    for t in range(T):
        row = []
        for i in range(N):
            g = (alpha[t][i] * beta[t][i]) / P_O if P_O > 0 else 0.0
            row.append({"t": t + 1, "state": state_names[i], "gamma": round(g, 6)})
        result.append(row)
    return result


# ─────────────────────────────────────────────
#  PART 2  —  Baum‑Welch (discrete, diagonal B)
# ─────────────────────────────────────────────

def baum_welch_discrete(pi_np, A_np, B_matrices, observations):
    T = len(observations)
    N = A_np.shape[0]

    # Forward
    alphas = []
    alpha = pi_np @ B_matrices[observations[0]]
    alphas.append(alpha.copy())
    for t in range(1, T):
        alpha = alpha @ A_np @ B_matrices[observations[t]]
        alphas.append(alpha.copy())
    likelihood = float(np.sum(alpha))

    # Backward
    betas = [None] * T
    betas[T - 1] = np.ones((N, 1))
    for t in range(T - 2, -1, -1):
        betas[t] = A_np @ B_matrices[observations[t + 1]] @ betas[t + 1]

    # E-step
    gammas = [(alphas[t] * betas[t].T) / likelihood for t in range(T)]
    xis = [
        np.diag(alphas[t][0]) @ A_np @ B_matrices[observations[t + 1]] @ np.diag(betas[t + 1][:, 0]) / likelihood
        for t in range(T - 1)
    ]

    # M-step
    new_pi = gammas[0]
    xi_sum = np.sum(xis, axis=0)
    gamma_sum_Tm1 = np.sum(gammas[:-1], axis=0).T   # (N,1)
    new_A = xi_sum / gamma_sum_Tm1

    gamma_sum_T = np.sum(gammas, axis=0)
    new_B = {}
    for obs_key in B_matrices:
        indicator = np.array([1 if o == obs_key else 0 for o in observations])
        num = np.sum([gammas[t][0] * indicator[t] for t in range(T)], axis=0)
        new_B[obs_key] = np.diag(num / gamma_sum_T[0])

    return new_pi, new_A, new_B, likelihood, alphas, betas, gammas, xis