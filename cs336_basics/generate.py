import os
import torch
from omegaconf import OmegaConf
from torch import nn, Tensor
from collections.abc import Callable, Iterable
from cs336_basics import bpe, layers, optim, training


def sample(logits: Tensor, temp: float, top_p: float) -> int:
    if temp == 0:
        return torch.max(logits, dim=0).indices.item()
    s_logits, s_ind = torch.sort(logits, descending=True)
    s_prob = layers.softmax(s_logits / temp, 0)
    cum = torch.cumsum(s_prob, 0)
    n = torch.searchsorted(cum, top_p) + 1
    # print(s_prob[:n])

    return s_ind[torch.multinomial(s_prob[:n], 1)].item()


def generate_token(model: layers.TransformerLM, seq: list[int], temp: float, top_p: float, end_token: int,
                   max_tokens: int = 1024) -> Iterable[int]:
    with torch.no_grad():
        for _ in range(max_tokens):
            tok = sample(model(torch.tensor(seq[-model.context_length:], device=model.device).unsqueeze(0))[0][-1],
                         temp, top_p)
            yield tok
            seq.append(tok)
            if tok == end_token:
                break


def generate(model: layers.TransformerLM, tokenizer: bpe.Tokenizer, prompt: str, temp: float, top_p: float,
             max_tokens: int = 1024) -> Iterable[str]:
    return tokenizer.decode_iterable(
        generate_token(model, tokenizer.encode(prompt), temp, top_p, tokenizer.vocab_idx[b'<|endoftext|>'], max_tokens))


if __name__ == "__main__":
    print('1')
    cfg = OmegaConf.load('configs/config_owt_small.yaml')
    device: torch.device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model = layers.TransformerLM(**cfg.model, device=device)
    tokenizer = bpe.Tokenizer.from_files('cs336_basics/vocab_owt.pkl', 'cs336_basics/merges_owt.pkl',
                                         ['<|endoftext|>'])
    # train = training.Training(cfg)
    # model = train.model
    # print(train.valid())
    training.load_checkpoint('runs/owt-test1-20260918-175429/best.pt', model)
    prompt = input('> ')
    for s in generate(model, tokenizer, prompt, 1.0, 0.8):
        print(s, end='')
        # pass