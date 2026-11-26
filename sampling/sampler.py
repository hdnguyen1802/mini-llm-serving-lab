import numpy as np 

def stable_softmax(logits): #prevent overflow

    max_logits = np.array(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(logits-max_logits)
    total = np.sum(exp_logits, axis=-1, keepdims=True)

    return exp_logits/total

def apply_temperature(logits, temperature): 
    # scale so that lower than 1 help top token more likely, higher gives other tokens a better chance.
    if temperature <=0:
        return logits
    else:
        return logits/temperature

def top_k_filter(logits, k):
    vocab_size = logits.shape[-1]
    if k >= vocab_size:
        return logits

    if k < 0:
        raise ValueError("k must be non-negative")
    if not np.issubdtype(logits.dtype, np.floating):
        raise TypeError("logits must support negative infinity")
    if k == 0:
        return np.full_like(logits, -np.inf)

    split = vocab_size - k
    partitioned = np.partition(logits, split, axis=-1)
    cutoff = partitioned[..., split:split + 1]

    filtered = logits.copy()
    filtered[logits < cutoff] = -np.inf
    return filtered

