import os
from typing import BinaryIO, Dict, Tuple, Set
from multiprocessing import Pool
from collections import Counter
from collections.abc import Iterable
from sortedcontainers import SortedSet
import regex as re
import pickle
from itertools import chain, islice
from functools import lru_cache
import cProfile
import codecs
from tqdm.auto import tqdm

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def find_chunk_boundaries(
        file: BinaryIO,
        desired_num_chunks: int,
        split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def pre_tokenize_chunk(path: str, special_pat: str, start: int, end: int, idx: int):
    c = Counter()
    with open(path, 'rb') as file:
        print(f'{idx} 开始工作')
        file.seek(start)
        chunk = file.read(end - start).decode("utf-8", errors="ignore")
        print(f'{idx} 区段读取完毕')
        # return list(map(partial(re.findall, PAT), re.split(special_pat, chunk)))
        l = re.split(special_pat, chunk)
        print(f'{idx} 区段内由特殊 token 分出 {len(l)} 个子区段')
        r = 10000
        s = 0
        ss = 0
        for I, i in enumerate(l):
            ll = re.findall(PAT, i)
            ss += len(ll)
            for j in ll:
                c[j] += 1
            if (I + 1) % r == 0:
                print(f'{idx}, {I} 完成，平均每子区段 pre-token 数 {ss / r}')
                s += ss
                ss = 0
        s += ss
        print(f'{idx} 完成，平均每子区段 pre-token 数 {s / len(l)}')
    return c


def pre_tokenize(path: str, special_tokens: list[str]) -> Counter[str]:
    # try:
    #     with open('pre_token.json', 'r') as f:
    #         return json.load(f)
    # except OSError:
    #     print('未找到pre_token结果')
    num_processes = 8
    with open(path, 'rb') as file:
        boundaries = find_chunk_boundaries(file, num_processes, b"<|endoftext|>")
    print('分段完成')
    print(boundaries)
    special_pat = "|".join(map(re.escape, special_tokens))
    assert len(special_pat) > 0
    with Pool(num_processes) as pool:
        res = pool.starmap(pre_tokenize_chunk,
                           zip([path] * num_processes, [special_pat] * num_processes, boundaries[:-1], boundaries[1:],
                               range(num_processes)))
    print('各进程处理完成')
    # pre_token = {}
    # for i in res:
    #     for j in i:
    #         for k in j:
    #             pre_token[k] = pre_token.get(k, 0) + 1
    pre_token = Counter()
    for i in res:
        pre_token += i
    print('结果合并完成')
    return pre_token


class DecLink:
    def __init__(self, pre_token: str):
        self.data = pre_token.encode('utf-8')
        self.n = len(self.data)
        self.l = [i - 1 for i in range(self.n + 1)]
        self.r = [i + 1 for i in range(self.n + 1)]
        # self.alive = set(range(self.n + 1))  # 调试用

    def get_init_pairs(self):
        return [((self.data[i - 1:i], self.data[i:i + 1]), i) for i in range(1, self.n)]

    def valid(self, x: int):
        return 0 <= x <= self.n

    def remove(self, x: int):
        # assert self.valid(x) and x in self.alive
        l1, r1 = self.l[x], self.r[x]
        # assert self.valid(l1) and self.valid(r1) and l1 in self.alive and r1 in self.alive
        add_pairs, rem_pairs = [], []
        l2, r2 = self.l[l1], self.r[r1]
        sl1, s, sr1 = self.data[l1:x], self.data[l1:r1], self.data[x:r1]
        # rem_pairs.append(((sl1, sr1), x))
        if self.valid(l2):
            # assert l2 in self.alive
            sl2 = self.data[l2:l1]
            rem_pairs.append(((sl2, sl1), l1))
            add_pairs.append(((sl2, s), l1))
        if self.valid(r2):
            # assert r2 in self.alive
            sr2 = self.data[r1:r2]
            rem_pairs.append(((sr1, sr2), r1))
            add_pairs.append(((s, sr2), r1))
        self.r[l1] = self.r[x]
        self.l[r1] = self.l[x]
        # self.alive.remove(x)
        return add_pairs, rem_pairs


def train(path: str, vocab_size: int, special_tokens: list[str]):
    weights = []
    data = []
    # sep = []
    pair_pos: Dict[Tuple[bytes, bytes], Set[Tuple[int, int]]] = {}
    pair_weight: Counter[Tuple[bytes, bytes]] = Counter()
    vocab = [bytes([i]) for i in range(256)]
    vocab.extend(map(str.encode, special_tokens))
    merges = []
    # vocab_set = set(vocab)
    assert len(vocab) <= vocab_size
    for p_tok, weight in pre_tokenize(path, special_tokens).items():
        weights.append(weight)
        # data.append(p_tok.encode('utf-8'))
        data.append(DecLink(p_tok))
        # sep.append(DecLink(n))
        for p, i in data[-1].get_init_pairs():
            pair_pos.setdefault(p, set())
            pair_pos[p].add((len(data) - 1, i))
            pair_weight[p] += weight
    s = SortedSet()
    for k, v in pair_weight.items():
        s.add((v, k))
    while len(s) > 0 and len(vocab) < vocab_size:
        _, p = s.pop(-1)
        pos = pair_pos[p]
        upd = {}
        rem_temp = set()
        for i, j in pos:
            if (i, j) in rem_temp:
                continue
            add_pairs, rem_pairs = data[i].remove(j)
            for q, k in rem_pairs:
                if p != q:
                    pair_pos[q].remove((i, k))
                    upd.setdefault(q, pair_weight[q])
                    pair_weight[q] -= weights[i]
                else:
                    rem_temp.add((i, k))
            for q, k in add_pairs:
                pair_pos.setdefault(q, set())
                pair_pos[q].add((i, k))
                upd.setdefault(q, pair_weight[q])
                pair_weight[q] += weights[i]
        pair_pos[p].clear()
        pair_weight[p] = 0
        for q, w in upd.items():
            if w > 0:
                s.remove((w, q))  # pair_weight非零当且仅当有(*,q)在s里面？
            if pair_weight[q] > 0:
                s.add((pair_weight[q], q))
        vocab.append(p[0] + p[1])
        merges.append((p[0], p[1]))
    return vocab, merges


class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]],
                 special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.vocab_idx = {v: i for i, v in vocab.items()}
        self.merges_pri = {p: i for i, p in enumerate(merges)}
        max_id = max(self.vocab.keys()) + 1
        if special_tokens is not None:
            special_tokens.sort(key=len, reverse=True)
            for s in special_tokens:
                token = s.encode('utf-8')
                if token in self.vocab_idx:
                    continue
                self.vocab[max_id] = token
                self.vocab_idx[token] = max_id
                max_id += 1
            self.special_pat = '(' + "|".join(map(re.escape, special_tokens)) + ')'
            self.special_set = set(special_tokens)
        else:
            self.special_pat = None
            self.special_set = set()

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        with open(vocab_filepath, 'rb') as f:
            vocab = dict(enumerate(pickle.load(f)))
        with open(merges_filepath, 'rb') as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)

    @lru_cache(maxsize=65536)
    def encode_pre_token(self, p_tok: str) -> list[int]:
        a = DecLink(p_tok)
        s = SortedSet()
        for i in range(1, a.n):
            pri = self.merges_pri.get((a.data[i - 1:i], a.data[i:i + 1]), -1)
            if pri >= 0:
                s.add((pri, i))
        while len(s) > 0:
            _, i = s.pop(0)
            add_pairs, rem_pairs = a.remove(i)
            for p, i in rem_pairs:
                pri = self.merges_pri.get(p, -1)
                if pri >= 0:
                    s.remove((pri, i))
            for p, i in add_pairs:
                pri = self.merges_pri.get(p, -1)
                if pri >= 0:
                    s.add((pri, i))
        res = []
        i = 0
        while i < a.n:
            substr = a.data[i:a.r[i]]
            res.append(self.vocab_idx[substr])
            i = a.r[i]
        return res

    def encode(self, text: str) -> list[int]:
        res = []
        texts = [text] if self.special_pat is None else re.split(self.special_pat, text)
        for s in texts:
            if s in self.special_set:
                res.append(self.vocab_idx[s.encode('utf-8')])
            else:
                res += chain.from_iterable(map(self.encode_pre_token, re.findall(PAT, s)))
        return res

    def encode_iterable(self, iterable: Iterable[str], log_tot: int = 0) -> Iterable[int]:
        for s in (tqdm(iterable, total=log_tot) if log_tot > 0 else iterable):
            yield from self.encode(s)

    def decode(self, ids: list[int]) -> str:
        # return ''.join(self.decode_iterable(ids))
        return b''.join(map(self.vocab.__getitem__, ids)).decode('utf-8', errors='replace')

    def decode_iterable(self, ids: Iterable[int]) -> Iterable[str]:
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        return (decoder.decode(self.vocab[i]) for i in ids)


if __name__ == "__main__":
    pr = cProfile.Profile()
    pr.enable()
    # # p_res = pre_tokenize('../tests/fixtures/corpus.en', ['<|endoftext|>'])
    # vocab, merges = train('../data/TinyStoriesV2-GPT4-train.txt', 10000, ['<|endoftext|>'])
    # with open('vocab.pkl', 'wb') as f:
    #     pickle.dump(vocab, f)
    # with open('merges.pkl', 'wb') as f:
    #     pickle.dump(merges, f)
    #
    # # with open('pre_token.json', 'w') as out_file:
    # #     json.dump(p_res, out_file)
    tokenizer = Tokenizer.from_files('vocab_tinystories.pkl', 'merges_tinystories.pkl', ['<|endoftext|>'])
    with open('../data/TinyStoriesV2-GPT4-train.txt', 'r') as f:
        for s in islice(f, 50000):
            tokenizer.encode(s)
    print(tokenizer.encode_pre_token.cache_info())

    pr.disable()
    pr.print_stats('tottime')

# , vocab_size: int, special_tokens: list[str]
