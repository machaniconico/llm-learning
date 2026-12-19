"""Independent behavioural probe for the M2 exercise (byte level BPE)."""

import random


def check(ns, fixtures):
    problems = []
    train, encode, decode = ns["train_bpe"], ns["encode"], ns["decode"]
    corpus = fixtures["corpus"]
    merges = [tuple(m) for m in fixtures["merges"]]
    got = [tuple(m) for m in train(corpus, len(merges))]
    if got != merges:
        problems.append("merges differ from fixture")
    for case in fixtures["encodeCases"]:
        if list(encode(case["text"], merges)) != case["ids"]:
            problems.append("encode %s" % case["id"])
            break
    small = "aaabdaaabac"
    pairs = [tuple(m) for m in train(small, 3)]
    if pairs != [(97, 97), (97, 98), (256, 257)]:
        problems.append("small corpus first merge")
    tie = [tuple(m) for m in train("abcd", 1)]
    if tie != [(97, 98)]:
        problems.append("tie break smallest pair")
    rng = random.Random(5)
    pool = [chr(c) for c in range(0x3041, 0x3060)] + [chr(0x1F600 + i) for i in range(8)] + [chr(0x0301), "a", "b", " "]
    for _ in range(60):
        text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 25)))
        ids = list(encode(text, merges))
        if decode(ids, merges) != text:
            problems.append("round trip")
            break
    if list(encode("", merges)) != []:
        problems.append("empty encode")
    if list(encode("A", [])) != [65]:
        problems.append("no merges is raw bytes")
    return problems
