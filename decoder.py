from typing import List, Tuple, Dict
import math
import torch


def ctc_greedy_decode(log_probs: torch.Tensor, blank: int = 0) -> List[int]:
    # log_probs: (T, V)
    probs = torch.argmax(log_probs, dim=-1).tolist()
    prev = None
    out = []
    for p in probs:
        if p != prev and p != blank:
            out.append(p)
        prev = p
    return out


def ctc_beam_search(
    log_probs: torch.Tensor,
    beam_size: int = 10,
    blank: int = 0,
) -> List[int]:
    # Based on prefix beam search (no LM).
    # log_probs: (T, V)
    T, V = log_probs.shape

    def logsumexp(a: float, b: float) -> float:
        if a == -math.inf:
            return b
        if b == -math.inf:
            return a
        if a > b:
            return a + math.log1p(math.exp(b - a))
        else:
            return b + math.log1p(math.exp(a - b))

    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, -math.inf)}  # (p_b, p_nb)

    for t in range(T):
        next_beams: Dict[Tuple[int, ...], Tuple[float, float]] = {}
        for prefix, (p_b, p_nb) in beams.items():
            for c in range(V):
                p = log_probs[t, c].item()
                if c == blank:
                    # extend with blank
                    nb = next_beams.get(prefix, (-math.inf, -math.inf))
                    next_beams[prefix] = (logsumexp(nb[0], p_b + p), logsumexp(nb[1], p_nb + p))
                else:
                    new_pref = prefix + (c,)
                    nb_new = next_beams.get(new_pref, (-math.inf, -math.inf))
                    if len(prefix) > 0 and c == prefix[-1]:
                        # same char as last
                        nb_same = next_beams.get(prefix, (-math.inf, -math.inf))
                        next_beams[prefix] = (nb_same[0], logsumexp(nb_same[1], p_nb + p))
                        next_beams[new_pref] = (nb_new[0], logsumexp(nb_new[1], p_b + p))
                    else:
                        next_beams[new_pref] = (nb_new[0], logsumexp(nb_new[1], logsumexp(p_b, p_nb) + p))
        # Prune
        beams = dict(sorted(next_beams.items(), key=lambda kv: logsumexp(kv[1][0], kv[1][1]), reverse=True)[:beam_size])

    best = max(beams.items(), key=lambda kv: logsumexp(kv[1][0], kv[1][1]))[0]
    # Collapse repeats in best prefix
    out: List[int] = []
    prev = None
    for c in best:
        if c != prev:
            out.append(c)
        prev = c
    return out